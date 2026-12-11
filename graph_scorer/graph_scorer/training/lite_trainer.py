"""Training loop for the matrix collaborative scorer in the lite Habitat environment."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from simulation_habitat import make_lite_rl_explore_env
    from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv
except Exception:  # pragma: no cover - simulation_habitat not installed
    make_lite_rl_explore_env = None  # type: ignore[assignment,misc]
    LiteRLExploreEnv = None  # type: ignore[assignment,misc]

try:
    from graph_scorer.model.scorer import CollaborativeScorer
except Exception:  # pragma: no cover - model not built yet
    CollaborativeScorer = None  # type: ignore[assignment,misc]

try:
    from graph_scorer.graph.builder import ScorerGraphBuilder
except Exception:  # pragma: no cover - graph not built yet
    ScorerGraphBuilder = None  # type: ignore[assignment,misc]

from graph_scorer.assignment import solve_assignment
from graph_scorer.training.history import build_lite_history_batch
from graph_scorer.training.losses import MultiTaskScorerLoss
from graph_scorer.model.rule_score import compute_rule_score
from graph_scorer.training.v22_losses import V22Phase1Loss
from graph_scorer.training.ablation_training_contract import (
    build_ablation_training_contract,
    is_controlled_ablation_config,
    require_matching_ablation_training_contract,
)

logger = logging.getLogger("graph_scorer.lite_trainer")


def _load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML config, returning a merged dict with defaults."""
    import yaml

    defaults = {
        "model": {
            "d_robot": 128,
            "d_frontier": 64,
            "d_visited": 32,
            "d_message": 64,
            "d_temporal": 128,
            "d_fusion": 128,
            "d_rc_context": 128,
            "d_rc_hidden": 512,
            "rc_num_heads": 4,
            "rc_num_layers": 1,
            "rc_max_seq_len": 20,
            "history_state_dim": 194,
            "history_max_seq_len": 20,
            "fusion_num_heads": 4,
            "fusion_num_layers": 1,
            "d_head_hidden": 64,
            "dropout": 0.1,
            "num_heads": 4,
        },
        "features": {
            "raw_robot": 23,
            "raw_frontier": 19,
            "raw_visited": 14,
            "raw_history_step": 194,
            "raw_action": 2,
        },
        "training": {
            "lr": 1e-4,
            "batch_size": 32,
            "max_episodes": 1000,
            "max_steps": 128,
            "gamma": 0.99,
        },
        "loss_weights": {
            "score": 1.0,
            "coverage_gain": 0.5,
            "travel_cost": 0.3,
            "comm_risk": 0.2,
            "switch_risk": 0.1,
        },
    }
    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r") as f:
            loaded = yaml.safe_load(f) or {}
        for key in loaded:
            if key in defaults and isinstance(defaults[key], dict) and isinstance(loaded[key], dict):
                defaults[key].update(loaded[key])
            else:
                defaults[key] = loaded[key]
    from graph_scorer.model.ablations import apply_scorer_ablation_config

    return apply_scorer_ablation_config(defaults)


class LiteScorerTrainer:
    """Trains ``CollaborativeScorer`` against ``LiteRLExploreEnv``."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        robot_count: int = 3,
        map_yaml: Optional[str] = None,
        device: str = "cpu",
        **kwargs: Any,
    ):
        if CollaborativeScorer is None:
            raise ImportError("CollaborativeScorer not available. Ensure graph_scorer.model is implemented.")
        if ScorerGraphBuilder is None:
            raise ImportError("ScorerGraphBuilder not available. Ensure graph_scorer.graph is implemented.")
        if make_lite_rl_explore_env is None:
            raise ImportError("simulation_habitat not available. Install the simulation_habitat package.")

        self.config = _load_config(config_path)
        self.robot_count = robot_count
        self.device = torch.device(device)
        self.history_max_seq_len = int(self.config["model"].get("history_max_seq_len", 20))

        env_kwargs: Dict[str, Any] = {"num_agents": robot_count}
        if map_yaml is not None:
            env_kwargs["map_yaml"] = map_yaml
        env_kwargs.update(kwargs)
        env_kwargs.setdefault("max_steps", self.config["training"]["max_steps"])
        self.env: LiteRLExploreEnv = make_lite_rl_explore_env(**env_kwargs)

        self.graph_builder = ScorerGraphBuilder(self.env)
        self.model = CollaborativeScorer(config=self.config).to(self.device)

        # v2.2 Phase 1 loss (default) or legacy MultiTaskScorerLoss
        use_v22 = bool(self.config.get("training", {}).get("use_v22_loss", True))
        if use_v22:
            self.criterion = V22Phase1Loss(
                lambda_rule_score=float(self.config.get("loss_weights", {}).get("rule_score", 0.1)),
                lambda_aux=float(self.config.get("loss_weights", {}).get("aux", 1.0)),
            ).to(self.device)
        else:
            self.criterion = MultiTaskScorerLoss(weights=self.config["loss_weights"]).to(self.device)
        self.use_v22_loss = use_v22

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.config["training"]["lr"]))

    def _mask_matrix(self, action_masks: Any, robot_names: Sequence[str], num_frontiers: int) -> torch.Tensor:
        mask = torch.ones((len(robot_names), num_frontiers), dtype=torch.bool, device=self.device)
        if action_masks is None:
            return mask
        for robot_idx, robot_name in enumerate(robot_names):
            if robot_name not in action_masks:
                continue
            row = action_masks[robot_name]
            if isinstance(row, torch.Tensor):
                row_t = row.to(device=self.device, dtype=torch.bool)
            else:
                row_t = torch.as_tensor(row, dtype=torch.bool, device=self.device)
            width = min(num_frontiers, row_t.numel())
            mask[robot_idx, :width] = row_t[:width]
            if width < num_frontiers:
                mask[robot_idx, width:] = False
        return mask

    def _actions_from_assignments(self, assignments: Dict[int, int], robot_names: Sequence[str], valid_mask: torch.Tensor) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for robot_idx, robot_name in enumerate(robot_names):
            if robot_idx in assignments:
                actions[robot_name] = int(assignments[robot_idx])
                continue
            valid = torch.where(valid_mask[robot_idx])[0]
            actions[robot_name] = int(valid[0].item()) if valid.numel() > 0 else 0
        return actions

    def _move_to_device(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {key: self._move_to_device(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            try:
                tensor = torch.as_tensor(value)
            except Exception:
                tensor = None
            else:
                return tensor.to(self.device)
            moved = [self._move_to_device(item) for item in value]
            return tuple(moved) if isinstance(value, tuple) else moved
        if hasattr(value, "__array__"):
            try:
                return torch.as_tensor(value).to(self.device)
            except Exception:
                return value
        return value

    def _build_targets(
        self,
        predictions: Dict[str, torch.Tensor],
        assignments: Dict[int, int],
        robot_names: Sequence[str],
        rewards: Dict[str, float],
        step_gain: float,
        valid_mask: torch.Tensor,
        previous_actions: Dict[str, int],
        actions: Dict[str, int],
    ) -> Dict[str, torch.Tensor]:
        num_robots, num_frontiers = predictions["scores"].shape
        assignment = torch.full((num_robots,), -1, dtype=torch.long, device=self.device)
        for robot_idx, frontier_idx in assignments.items():
            if robot_idx < num_robots and frontier_idx < num_frontiers:
                assignment[robot_idx] = int(frontier_idx)

        reward_values = torch.tensor(
            [float(rewards.get(name, 0.0)) for name in robot_names],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)
        actual_switch = torch.zeros(num_robots, num_frontiers, dtype=torch.float32, device=self.device)
        for robot_idx, robot_name in enumerate(robot_names):
            previous = previous_actions.get(robot_name)
            current = actions.get(robot_name)
            if previous is not None and current is not None and previous != current and current < num_frontiers:
                actual_switch[robot_idx, current] = 1.0

        return {
            "assignment": assignment,
            "actual_gain": torch.full((num_robots, num_frontiers), float(step_gain), dtype=torch.float32, device=self.device),
            "actual_cost": -reward_values.expand(num_robots, num_frontiers),
            "actual_comm_disconnect": torch.zeros(num_robots, num_frontiers, dtype=torch.float32, device=self.device),
            "actual_switch": actual_switch,
            "valid_mask": valid_mask,
        }

    def _build_aux_labels(
        self,
        predictions: Dict[str, torch.Tensor],
        robot_names: Sequence[str],
        step_gain: float,
        valid_mask: torch.Tensor,
        assignments: Dict[int, int],
    ) -> Dict[str, torch.Tensor]:
        """Build auxiliary one-step labels from env state (v2.2 Phase 1).

        Uses simplified approximations for online training:
        - has_exploration_event: 1 if step_gain > 0
        - delta_frontier_opportunity: step_gain (proxy)
        - target_frontier_valid_t1: 1 for assigned frontiers
        - energy_used_wh: small constant per step
        - compute_delay_ms: small constant per step
        - comm_risk: 0 (placeholder)
        """
        num_robots, num_frontiers = predictions["scores"].shape
        device = self.device

        # has_exploration_event: 1 if any coverage was gained
        has_event = torch.full((num_robots, num_frontiers), float(step_gain > 0), device=device)

        # delta_frontier_opportunity: proxy as step_gain
        delta_opp = torch.full((num_robots, num_frontiers), float(step_gain), device=device)

        # target_frontier_valid_t1: 1 for assigned frontiers
        target_valid = torch.zeros(num_robots, num_frontiers, device=device)
        for r_idx, f_idx in assignments.items():
            if r_idx < num_robots and f_idx < num_frontiers:
                target_valid[r_idx, f_idx] = 1.0

        # energy_used_wh: small constant per step (approx 0.5 Wh)
        energy = torch.full((num_robots, num_frontiers), 0.5, device=device)

        # compute_delay_ms: small constant (approx 5 ms)
        compute = torch.full((num_robots, num_frontiers), 5.0, device=device)

        # comm_risk: 0 placeholder
        comm_risk = torch.zeros(num_robots, num_frontiers, device=device)

        return {
            "has_exploration_event": has_event,
            "delta_frontier_opportunity": delta_opp,
            "target_frontier_valid_t1": target_valid,
            "energy_used_wh": energy,
            "compute_delay_ms": compute,
            "comm_risk": comm_risk,
        }

    def _forward_with_lite_history(self, graph_data_gpu, robot_names: Sequence[str], valid_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            robot_emb, frontier_emb, _ = self.model.encoder(graph_data_gpu)
            history_batch = build_lite_history_batch(
                self.env,
                robot_names,
                robot_emb,
                frontier_emb,
                max_len=self.history_max_seq_len,
                device=self.device,
            )
            path_data = None
            if hasattr(self.env, "get_visualization_state"):
                try:
                    from graph_scorer.path_features import build_path_data

                    path_data = build_path_data(self.env.get_visualization_state())
                except Exception:
                    path_data = None
            if path_data is not None:
                history_batch["path_data"] = self._move_to_device(path_data)
        return self.model(graph_data_gpu, history_data=history_batch, frontier_mask=valid_mask)

    def train_episode(self) -> Dict[str, float]:
        """Run one training episode and return average losses."""
        self.model.train()
        self.env.reset()
        robot_names = list(self.env.robot_names)
        episode_losses: List[Dict[str, float]] = []
        previous_actions: Dict[str, int] = {}
        prev_coverage = 0.0

        for _ in range(int(self.config["training"]["max_steps"])):
            graph_data = self.graph_builder.build_graph(self.env).to(self.device)
            num_frontiers = int(graph_data["frontier"].x.size(0))
            if num_frontiers == 0:
                break

            valid_mask = self._mask_matrix(self.env.get_action_masks(), robot_names, num_frontiers)
            predictions = self._forward_with_lite_history(graph_data, robot_names, valid_mask)
            assignment_result = solve_assignment(predictions["scores"], valid_mask=valid_mask, maximize=True)
            assignments = assignment_result["assignments"]
            actions = self._actions_from_assignments(assignments, robot_names, valid_mask)

            _, rewards, done, info = self.env.step(actions)
            done = bool(done) if not isinstance(done, dict) else any(done.values())

            current_coverage = float(info.get("coverage_rate", getattr(self.env, "coverage_rate", 0.0)))
            step_gain = max(0.0, current_coverage - prev_coverage)
            prev_coverage = current_coverage

            targets = self._build_targets(
                predictions,
                assignments,
                robot_names,
                rewards,
                step_gain,
                valid_mask,
                previous_actions,
                actions,
            )

            if self.use_v22_loss:
                # v2.2: compute rule-score and aux labels
                with torch.no_grad():
                    path_data = None
                    if hasattr(self.env, "get_visualization_state"):
                        try:
                            from graph_scorer.path_features import build_path_data
                            path_data = build_path_data(self.env.get_visualization_state())
                        except Exception:
                            path_data = None
                    path_data_gpu = self._move_to_device(path_data) if path_data else None

                    rule_score = compute_rule_score(
                        graph_data, path_data=path_data_gpu, valid_mask=valid_mask,
                    )

                    distance_norm = None
                    if path_data_gpu and "topo_path_length" in path_data_gpu:
                        topo = path_data_gpu["topo_path_length"]
                        max_d = topo[topo < float("inf")].max() if (topo < float("inf")).any() else 1.0
                        distance_norm = (topo / max_d.clamp(min=1e-6)).clamp(0, 1)

                aux_labels = self._build_aux_labels(
                    predictions, robot_names, step_gain, valid_mask, assignments,
                )

                loss_dict = self.criterion(
                    predictions, rule_score, aux_labels,
                    valid_mask=valid_mask, distance_norm=distance_norm,
                )
            else:
                loss_dict = self.criterion(predictions, targets)

            self.optimizer.zero_grad()
            loss_dict["total"].backward()
            self.optimizer.step()

            previous_actions = dict(actions)
            episode_losses.append({k: float(v.detach().item()) for k, v in loss_dict.items()})
            if done:
                break

        if not episode_losses:
            if self.use_v22_loss:
                return {"total": 0.0, "rule_score_kl": 0.0, "aux_total": 0.0,
                        "aux_event": 0.0, "aux_opportunity": 0.0, "aux_valid": 0.0,
                        "aux_energy": 0.0, "aux_compute": 0.0, "aux_comm": 0.0}
            return {"total": 0.0, "score": 0.0, "coverage_gain": 0.0, "travel_cost": 0.0, "comm_risk": 0.0, "switch_risk": 0.0}
        return {key: sum(loss[key] for loss in episode_losses) / len(episode_losses) for key in episode_losses[0]}

    def train(self, max_episodes: Optional[int] = None) -> List[Dict[str, float]]:
        if max_episodes is None:
            max_episodes = int(self.config["training"]["max_episodes"])

        all_losses: List[Dict[str, float]] = []
        for ep in range(max_episodes):
            t0 = time.monotonic()
            loss_dict = self.train_episode()
            all_losses.append(loss_dict)
            logger.info(
                "Episode %d/%d loss=%.4f score=%.4f gain=%.4f cost=%.4f (%.1fs)",
                ep + 1,
                max_episodes,
                loss_dict["total"],
                loss_dict["score"],
                loss_dict["coverage_gain"],
                loss_dict["travel_cost"],
                time.monotonic() - t0,
            )
        return all_losses

    @torch.no_grad()
    def evaluate(self, num_episodes: int = 10) -> Dict[str, Any]:
        """Evaluate with greedy Hungarian assignment from score matrices."""
        self.model.eval()
        coverages: List[float] = []
        steps_list: List[int] = []

        for _ in range(num_episodes):
            self.env.reset()
            robot_names = list(self.env.robot_names)
            prev_coverage = 0.0
            ep_steps = 0

            for _ in range(int(self.config["training"]["max_steps"])):
                graph_data = self.graph_builder.build_graph(self.env).to(self.device)
                num_frontiers = int(graph_data["frontier"].x.size(0))
                if num_frontiers == 0:
                    break

                valid_mask = self._mask_matrix(self.env.get_action_masks(), robot_names, num_frontiers)
                predictions = self._forward_with_lite_history(graph_data, robot_names, valid_mask)
                assignment_result = solve_assignment(predictions["scores"], valid_mask=valid_mask, maximize=True)
                actions = self._actions_from_assignments(assignment_result["assignments"], robot_names, valid_mask)

                _, _, done, info = self.env.step(actions)
                done = bool(done) if not isinstance(done, dict) else any(done.values())
                ep_steps += 1
                prev_coverage = float(info.get("coverage_rate", getattr(self.env, "coverage_rate", prev_coverage)))
                if done:
                    break

            coverages.append(prev_coverage)
            steps_list.append(ep_steps)

        return {
            "avg_coverage": float(np.mean(coverages)) if coverages else 0.0,
            "avg_steps": float(np.mean(steps_list)) if steps_list else 0.0,
            "avg_total_loss": 0.0,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
                "ablation_training_contract": build_ablation_training_contract(
                    self.config
                ),
            },
            path,
        )
        logger.info("Saved checkpoint to %s", path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        current_config = getattr(self, "config", {}) or {}
        checkpoint_config = checkpoint.get("config") or {}
        exact_ablation_resume = bool(
            is_controlled_ablation_config(current_config)
            or is_controlled_ablation_config(checkpoint_config)
        )
        if exact_ablation_resume:
            require_matching_ablation_training_contract(
                current_config=current_config,
                checkpoint_config=checkpoint_config,
                checkpoint_contract=checkpoint.get(
                    "ablation_training_contract"
                ),
            )
            self.model.load_state_dict(
                checkpoint["model_state_dict"], strict=True
            )
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            load_result = self.model.load_state_dict(
                checkpoint["model_state_dict"], strict=False
            )
            if load_result.missing_keys or load_result.unexpected_keys:
                logger.warning(
                    "Loaded checkpoint %s with state-dict drift: missing_keys=%s unexpected_keys=%s",
                    path,
                    load_result.missing_keys,
                    load_result.unexpected_keys,
                )
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception as exc:
                logger.warning("Loaded checkpoint %s with optimizer drift: %s", path, exc)
        logger.info("Loaded checkpoint from %s", path)
