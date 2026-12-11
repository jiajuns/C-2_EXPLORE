"""Inference wrapper for the vendored NeuralCoMapping actor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from .adapter import NeuralCoMappingAdapter, NeuralCoMappingInputs
from .gnn import GNN


class NeuralCoMappingScorer:
    """CPU-only NeuralCoMapping dense scorer for the Lite rollout harness."""

    INVALID_SCORE = -1.0e9

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        seed: int = 0,
        num_gnn_layers: int = 3,
        use_history: bool = True,
        canvas_size: Optional[int] = None,
        robot_count: Optional[int] = None,
        allow_canvas_size_ood: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.num_gnn_layers = int(num_gnn_layers)
        self.use_history = bool(use_history)
        self.gnn_layers = ["self", "cross"] * self.num_gnn_layers
        self.canvas_size = None if canvas_size is None else int(canvas_size)
        self.expected_robot_count = (
            None if robot_count is None else int(robot_count)
        )
        self.adapter = NeuralCoMappingAdapter(
            canvas_size=self.canvas_size,
            allow_canvas_size_ood=bool(allow_canvas_size_ood),
        )
        self.model: Optional[GNN] = None
        self._checkpoint_path: Optional[Path] = None
        self._loaded_checkpoint: Optional[Path] = None
        self._checkpoint_payload: Optional[Mapping[str, Any]] = None
        self.checkpoint_metadata: Optional[Mapping[str, Any]] = None
        self._last_batch: Optional[NeuralCoMappingInputs] = None
        self.load(checkpoint_path)

    def load(
        self, checkpoint_path: Optional[str | Path] = None
    ) -> "NeuralCoMappingScorer":
        """Select an optional upstream actor checkpoint for CPU inference."""

        self._checkpoint_path = (
            None if checkpoint_path is None else Path(checkpoint_path).expanduser()
        )
        self._loaded_checkpoint = None
        self._checkpoint_payload = None
        self.checkpoint_metadata = None
        if self._checkpoint_path is not None:
            checkpoint = torch.load(
                self._checkpoint_path,
                map_location=torch.device("cpu"),
                weights_only=False,
            )
            if not isinstance(checkpoint, Mapping):
                raise ValueError("NeuralCoMapping checkpoint must be a mapping")
            self._checkpoint_payload = checkpoint
            metadata = checkpoint.get("ncm_metadata")
            if metadata is not None:
                if not isinstance(metadata, Mapping):
                    raise ValueError("checkpoint ncm_metadata must be a mapping")
                self._apply_checkpoint_metadata(metadata)
            if self.model is not None:
                self._load_actor_checkpoint(self._checkpoint_path)
        return self

    def _apply_checkpoint_metadata(self, metadata: Mapping[str, Any]) -> None:
        canvas_size = metadata.get("canvas_size")
        if canvas_size is not None:
            checkpoint_canvas = int(canvas_size)
            if self.canvas_size is not None and self.canvas_size != checkpoint_canvas:
                raise ValueError(
                    "checkpoint canvas_size does not match scorer configuration: "
                    f"{checkpoint_canvas} != {self.canvas_size}"
                )
            self.canvas_size = checkpoint_canvas
            self.adapter.canvas_size = checkpoint_canvas

        robot_count = metadata.get("robot_count")
        if robot_count is not None:
            checkpoint_robots = int(robot_count)
            if (
                self.expected_robot_count is not None
                and self.expected_robot_count != checkpoint_robots
            ):
                raise ValueError(
                    "checkpoint robot_count does not match scorer configuration: "
                    f"{checkpoint_robots} != {self.expected_robot_count}"
                )
            self.expected_robot_count = checkpoint_robots

        use_history = metadata.get("use_history")
        if use_history is not None and bool(use_history) != self.use_history:
            raise ValueError(
                "checkpoint use_history does not match scorer configuration: "
                f"{bool(use_history)} != {self.use_history}"
            )

        layer_spec = metadata.get("gnn_layers")
        if layer_spec is not None and list(layer_spec) != self.gnn_layers:
            raise ValueError(
                "checkpoint gnn_layers does not match scorer configuration: "
                f"{list(layer_spec)} != {self.gnn_layers}"
            )
        self.checkpoint_metadata = dict(metadata)

    def reset(self) -> None:
        self.adapter.reset()
        self._last_batch = None

    def _ensure_model(self, input_shape: Sequence[int]) -> GNN:
        if self.model is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                self.model = GNN(
                    tuple(int(value) for value in input_shape),
                    self.gnn_layers,
                    self.use_history,
                    0,
                )
            self.model.to(torch.device("cpu"))
            self.model.eval()
        if (
            self._checkpoint_path is not None
            and self._loaded_checkpoint != self._checkpoint_path
        ):
            self._load_actor_checkpoint(self._checkpoint_path)
        return self.model

    @staticmethod
    def _actor_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
        state = checkpoint
        if isinstance(state, Mapping) and "network" in state:
            state = state["network"]
        elif isinstance(state, Mapping) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, Mapping) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, Mapping):
            raise ValueError("NeuralCoMapping checkpoint does not contain a state dict")

        actor_state = {}
        for original_key, value in state.items():
            key = str(original_key)
            while key.startswith("module."):
                key = key[len("module.") :]
            if key.startswith("network."):
                key = key[len("network.") :]
            if key.startswith("actor."):
                key = key[len("actor.") :]
                actor_state[key] = value
            elif key.startswith("kenc.") or key.startswith("gnn."):
                actor_state[key] = value
        if not actor_state:
            raise ValueError("NeuralCoMapping checkpoint has no actor parameters")
        return actor_state

    def _load_actor_checkpoint(self, path: Path) -> None:
        if self.model is None:
            return
        checkpoint = self._checkpoint_payload
        if checkpoint is None:
            checkpoint = torch.load(
                path,
                map_location=torch.device("cpu"),
                weights_only=False,
            )
        self.model.actor.load_state_dict(self._actor_state_dict(checkpoint), strict=True)
        self.model.eval()
        self._loaded_checkpoint = path

    def _forward_nonzero_scores(
        self,
        model: GNN,
        batch: NeuralCoMappingInputs,
    ) -> torch.Tensor:
        position_history = batch.inputs[:, 6] if self.use_history else None
        goal_history = batch.inputs[:, 7] if self.use_history else None
        score_batches = model.actor(
            batch.inputs[:, :6],
            batch.inputs[:, 8:],
            position_history,
            goal_history,
            batch.extras,
        )
        return score_batches[0]

    def score(
        self,
        env: Any,
        robot_names: Sequence[str],
        num_frontiers: int,
        valid_mask: torch.Tensor,
    ) -> torch.FloatTensor:
        """Return server-belief NeuralCoMapping scores in harness column order."""

        prepared = self.prepare(env, robot_names, num_frontiers, valid_mask)
        return self.score_prepared(*prepared)

    def prepare(
        self,
        env: Any,
        robot_names: Sequence[str],
        num_frontiers: int,
        valid_mask: torch.Tensor,
    ) -> tuple[NeuralCoMappingInputs, GNN, torch.Tensor]:
        """Build causal raster inputs outside the formal forward timer."""

        if (
            self.expected_robot_count is not None
            and len(robot_names) != self.expected_robot_count
        ):
            raise ValueError(
                "checkpoint robot_count does not match rollout robot count: "
                f"{self.expected_robot_count} != {len(robot_names)}"
            )

        batch = self.adapter.build(env, robot_names, int(num_frontiers))
        model = self._ensure_model(batch.inputs.shape[1:])
        mask = torch.as_tensor(valid_mask, dtype=torch.bool, device="cpu")
        expected_shape = (len(robot_names), int(num_frontiers))
        if tuple(mask.shape) != expected_shape:
            raise ValueError("valid_mask must have shape [num_robots, num_frontiers]")
        return batch, model, mask

    def score_prepared(
        self,
        batch: NeuralCoMappingInputs,
        model: GNN,
        mask: torch.Tensor,
    ) -> torch.FloatTensor:
        """Run only actor forward and score scatter/masking."""

        with torch.no_grad():
            nonzero_scores = self._forward_nonzero_scores(model, batch).detach().cpu()
        scores = torch.empty(tuple(mask.shape), dtype=torch.float32)
        scores[:, batch.frontier_nonzero_to_index] = nonzero_scores.to(
            dtype=torch.float32
        )
        scores.masked_fill_(~mask, self.INVALID_SCORE)
        self._last_batch = batch
        return scores

    def record_goals(self, assignments: Mapping[Any, int]) -> None:
        if self._last_batch is None:
            return
        self.adapter.record_goals(assignments, self._last_batch)
