"""Inference wrapper for CollaborativeScorer in lite Habitat-style environments."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

import logging
import numpy as np
import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.training.aux_head_acceptance import (
    reconcile_head_acceptance_bindings,
    validate_head_acceptance_bindings,
)
from graph_scorer.switch_public_identity import build_public_keep_identity

logger = logging.getLogger("graph_scorer.habitat.wrapper")

try:
    from graph_scorer.model.scorer import CollaborativeScorer
except Exception:  # pragma: no cover - model not built yet
    CollaborativeScorer = None  # type: ignore[assignment,misc]


class HabitatScorerWrapper:
    """Loads a scorer checkpoint and exposes matrix scoring/assignment helpers."""

    def __init__(self, model_path: str, device: str = "cpu", **model_kwargs: Any):
        if CollaborativeScorer is None:
            raise ImportError("CollaborativeScorer not available. Ensure graph_scorer.model is implemented.")

        self.device = torch.device(device)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config")
        if config is None:
            config = model_kwargs.get("config")
        raw_aux_contract = checkpoint.get("aux_contract")

        self.model = CollaborativeScorer(config=config).to(self.device)
        exact_ablation_checkpoint = bool(
            self.model.ablation.active_names
            or ((config or {}).get("offline_training") or {}).get(
                "ablation_full_retrain", False
            )
        )
        acceptance = (
            raw_aux_contract.get("head_acceptance")
            if isinstance(raw_aux_contract, Mapping)
            else None
        )
        has_content_bound_acceptance = isinstance(acceptance, Mapping)
        load_result = self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=exact_ablation_checkpoint or has_content_bound_acceptance,
        )
        if load_result.missing_keys or load_result.unexpected_keys:
            logger.warning(
                "Loaded checkpoint %s with state-dict drift: missing_keys=%s unexpected_keys=%s",
                model_path,
                load_result.missing_keys,
                load_result.unexpected_keys,
            )
        if isinstance(raw_aux_contract, Mapping):
            if has_content_bound_acceptance:
                bindings = acceptance.get("bindings")
                required = (
                    tuple(str(name) for name in bindings)
                    if isinstance(bindings, Mapping)
                    else ()
                )
                acceptance_report = validate_head_acceptance_bindings(
                    raw_aux_contract,
                    self.model.state_dict(),
                    config or {},
                    required_heads=required,
                )
                if not acceptance_report["all_required_valid"]:
                    raise RuntimeError(
                        "checkpoint physical acceptance does not match loaded "
                        f"runtime: {acceptance_report['invalid_heads']}"
                    )
            self.aux_contract = reconcile_head_acceptance_bindings(
                raw_aux_contract,
                self.model.state_dict(),
                config or {},
            )
        else:
            self.aux_contract = None
        self.model.eval()

    def _move_history(self, history_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if history_data is None:
            return None
        hist_gpu: Dict[str, Any] = {}
        for key, val in history_data.items():
            if isinstance(val, torch.Tensor):
                hist_gpu[key] = val.to(self.device)
            elif isinstance(val, np.ndarray):
                dtype = torch.bool if key.endswith("mask") or key == "mask" else torch.float32
                hist_gpu[key] = torch.tensor(val, dtype=dtype, device=self.device)
            else:
                hist_gpu[key] = val
        return hist_gpu

    def _public_keep_identity(
        self,
        history_data: Optional[Mapping[str, Any]],
        frontier_xys: Any,
        action_mask: torch.Tensor,
    ):
        """Build explicit identity for the wrapper's scorer/decoder pair."""

        if not bool(
            getattr(self.model, "physical_switch_explicit_public_keep_identity", False)
        ):
            return None
        if history_data is None:
            raise ValueError(
                "explicit Physical Switch wrapper calls require history_data"
            )
        history_mask = torch.as_tensor(history_data.get("history_mask"), dtype=torch.bool)
        target_xy = torch.as_tensor(
            history_data.get("history_target_xy"), dtype=torch.float64
        )
        target_present = torch.as_tensor(
            history_data.get("history_target_present"), dtype=torch.bool
        )
        if history_mask.dim() != 2 or target_xy.dim() != 3 or target_present.dim() != 2:
            raise ValueError("explicit Physical Switch wrapper history lock fields are malformed")
        n = int(action_mask.size(0))
        locked_xy = torch.zeros((n, 2), dtype=torch.float64)
        present = torch.zeros((n,), dtype=torch.bool)
        for ridx in range(n):
            valid = torch.where(history_mask[ridx])[0]
            if valid.numel() == 0:
                continue
            last = int(valid[-1].item())
            present[ridx] = bool(target_present[ridx, last])
            if bool(present[ridx]):
                locked_xy[ridx] = target_xy[ridx, last, :2]
        return build_public_keep_identity(
            frontier_xys,
            action_mask.detach().cpu(),
            locked_xy,
            present,
            tolerance_m=float(
                getattr(self.model, "physical_switch_match_tolerance_m", 1.5)
            ),
            provenance={
                "source": "habitat_wrapper_decision_layer_public_frontier_order",
                "teacher_labels_used": False,
                "after_state_used": False,
            },
        )

    @torch.no_grad()
    def score_matrix(
        self,
        graph_data: Any,
        history_data: Optional[Dict[str, Any]] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return raw score matrix ``[N, M]`` as numpy."""
        if bool(
            getattr(self.model, "physical_switch_explicit_public_keep_identity", False)
        ):
            raise ValueError(
                "explicit Physical Switch score_matrix requires frontier order and "
                "deployment context; use assign(... robot_names/frontier_xys)"
            )
        graph_data_gpu = graph_data.to(self.device)
        mask = None
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
        predictions = self.model(
            graph_data_gpu,
            history_data=self._move_history(history_data),
            frontier_mask=mask,
            emit_aux=False,
        )
        return predictions["scores"].cpu().numpy()

    @torch.no_grad()
    def assign(
        self,
        graph_data: Any,
        history_data: Optional[Dict[str, Any]] = None,
        action_mask: Optional[np.ndarray] = None,
        *,
        robot_names: Optional[Any] = None,
        frontier_xys: Optional[Any] = None,
        switch_penalty_alpha: float = 0.0,
        switch_penalty_mode: str = "const",
        switch_penalty_const: float = 0.15,
        switch_penalty_warmup_steps: int = 0,
        switch_advantage_enabled: bool = False,
        switch_advantage_margin: float = 0.0,
        comm_penalty_beta: float = 0.0,
        allow_untrained_heads: bool = False,
        return_decision_details: bool = False,
    ) -> Dict[Any, Any]:
        """Assign robots to frontiers.

        Default call (no decoder context) is the LEGACY STATIC path: bare
        Hungarian over raw scores, with no hysteresis/comm penalty — it does
        NOT match the formal rollout eval / DAgger deployment decoder. Pass
        ``robot_names`` + ``frontier_xys`` (and ``history_data``) to route
        through ``decode_assignment``. Requesting a penalty without that
        context raises instead of silently degrading to the bare solver.
        """
        wants_deployment = (
            float(switch_penalty_alpha) > 0.0
            or float(comm_penalty_beta) > 0.0
            or bool(switch_advantage_enabled)
        )
        has_context = robot_names is not None and frontier_xys is not None
        if wants_deployment and not has_context:
            raise ValueError(
                "assign(): switch/comm penalties need the deployment decoder context "
                "(robot_names + frontier_xys); refusing to silently fall back to bare Hungarian"
            )
        if not has_context:
            scores = self.score_matrix(graph_data, history_data=history_data, action_mask=action_mask)
            return solve_assignment(scores, valid_mask=action_mask, maximize=True)["assignments"]

        from graph_scorer.inference.decoder import decode_assignment

        memory_off = bool(self.model.ablation.disable_memory)
        if memory_off and (
            float(switch_penalty_alpha) > 0.0
            or bool(switch_advantage_enabled)
        ):
            raise ValueError(
                "memory-off checkpoint forbids history-based switch decoding"
            )

        graph_data_gpu = graph_data.to(self.device)
        mask = None
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
        if mask is None and bool(
            getattr(self.model, "physical_switch_explicit_public_keep_identity", False)
        ):
            mask = torch.ones(
                int(graph_data_gpu["robot"].x.size(0)),
                int(graph_data_gpu["frontier"].x.size(0)),
                dtype=torch.bool,
                device=self.device,
            )
        public_keep_identity = self._public_keep_identity(
            history_data,
            frontier_xys,
            mask,
        )
        needs_aux = bool(
            getattr(self.model, "physical_switch_explicit_public_keep_identity", False)
        ) or bool(switch_advantage_enabled) or float(comm_penalty_beta) > 0.0 or (
            float(switch_penalty_alpha) > 0.0 and str(switch_penalty_mode) == "head"
        )
        predictions = self.model(
            graph_data_gpu,
            history_data=self._move_history(history_data),
            frontier_mask=mask,
            physical_switch_action_mask=mask if public_keep_identity is not None else None,
            public_keep_identity=public_keep_identity,
            emit_aux=needs_aux,
        )
        if memory_off and predictions.get("private_scores") is not None:
            raise ValueError(
                "memory-off checkpoint forbids history-dependent private KEEP decoding"
            )
        scores_t = predictions["scores"].detach().cpu()
        valid = (
            torch.as_tensor(action_mask, dtype=torch.bool)
            if action_mask is not None
            else torch.ones_like(scores_t, dtype=torch.bool)
        )
        decoded = decode_assignment(
            scores_t,
            valid,
            robot_names=list(robot_names),
            frontier_xys=list(frontier_xys),
            history=None if memory_off else history_data,
            aux_predictions=predictions.get("aux_predictions") or {},
            switch_penalty_alpha=float(switch_penalty_alpha),
            switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
            switch_penalty_mode=str(switch_penalty_mode),
            switch_penalty_const=float(switch_penalty_const),
            switch_advantage_enabled=bool(switch_advantage_enabled),
            switch_advantage_margin=float(switch_advantage_margin),
            comm_penalty_beta=float(comm_penalty_beta),
            aux_contract=self.aux_contract,
            allow_untrained_heads=bool(allow_untrained_heads),
            private_scores=predictions.get("private_scores"),
            private_column_semantic=(
                None
                if memory_off or history_data is None
                else history_data.get("private_column_semantic")
            ),
            public_keep_identity=public_keep_identity,
            physical_switch_keep_match_contract=getattr(
                self.model, "physical_switch_keep_match_contract", None
            ),
            physical_switch_public_keep_input_contract=getattr(
                self.model, "physical_switch_public_keep_input_contract", None
            ),
        )
        if predictions.get("private_scores") is not None:
            if not bool(return_decision_details):
                raise ValueError(
                    "private-score checkpoints require return_decision_details=True; "
                    "a private M+i column is not a frontier index"
                )
            return decoded
        return decoded if bool(return_decision_details) else decoded["assignments"]

    @torch.no_grad()
    def assign_with_consequence_explanations(
        self,
        graph_data: Any,
        *,
        robot_names: Any,
        frontier_xys: Any,
        history_data: Optional[Dict[str, Any]] = None,
        action_mask: Optional[np.ndarray] = None,
        validated_heads: Optional[Iterable[str]] = None,
        audit_group_id: Optional[str] = None,
        switch_penalty_alpha: float = 0.0,
        switch_penalty_mode: str = "const",
        switch_penalty_const: float = 0.15,
        switch_penalty_warmup_steps: int = 0,
        switch_advantage_enabled: bool = False,
        switch_advantage_margin: float = 0.0,
        comm_penalty_beta: float = 0.0,
        allow_untrained_heads: bool = False,
    ) -> Dict[str, Any]:
        """Assign once and audit the selected frontier with validated heads.

        This explicit API always requests auxiliary predictions, then reports
        their physical values and within-row ranks.  The explanation contract
        labels the result as audit-only: ScoreHead/Hungarian remains the
        assignment source unless an explicitly configured decoder penalty is
        active.  The legacy :meth:`assign` behavior and return type are
        unchanged.
        """

        from graph_scorer.inference.decoder import decode_assignment
        from graph_scorer.inference.explanations import (
            build_assignment_consequence_explanations,
        )

        names = list(robot_names)
        frontiers = list(frontier_xys)
        graph_data_gpu = graph_data.to(self.device)
        mask_gpu = None
        if action_mask is not None:
            mask_gpu = torch.as_tensor(
                action_mask, dtype=torch.bool, device=self.device
            )
        if mask_gpu is None and bool(
            getattr(self.model, "physical_switch_explicit_public_keep_identity", False)
        ):
            mask_gpu = torch.ones(
                int(graph_data_gpu["robot"].x.size(0)),
                int(graph_data_gpu["frontier"].x.size(0)),
                dtype=torch.bool,
                device=self.device,
            )
        public_keep_identity = self._public_keep_identity(
            history_data,
            frontiers,
            mask_gpu,
        )
        predictions = self.model(
            graph_data_gpu,
            history_data=self._move_history(history_data),
            frontier_mask=mask_gpu,
            physical_switch_action_mask=(
                None
                if public_keep_identity is None
                else public_keep_identity.action_mask.to(self.device)
            ),
            public_keep_identity=public_keep_identity,
            emit_aux=True,
        )
        memory_off = bool(self.model.ablation.disable_memory)
        if memory_off and (
            float(switch_penalty_alpha) > 0.0
            or bool(switch_advantage_enabled)
            or predictions.get("private_scores") is not None
        ):
            raise ValueError(
                "memory-off checkpoint forbids history-based switch/private decoding"
            )
        scores = predictions["scores"].detach().cpu()
        valid = (
            torch.as_tensor(action_mask, dtype=torch.bool)
            if action_mask is not None
            else torch.ones_like(scores, dtype=torch.bool)
        )
        decoded = decode_assignment(
            scores,
            valid,
            robot_names=names,
            frontier_xys=frontiers,
            history=None if memory_off else history_data,
            aux_predictions=predictions.get("aux_predictions") or {},
            switch_penalty_alpha=float(switch_penalty_alpha),
            switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
            switch_penalty_mode=str(switch_penalty_mode),
            switch_penalty_const=float(switch_penalty_const),
            switch_advantage_enabled=bool(switch_advantage_enabled),
            switch_advantage_margin=float(switch_advantage_margin),
            comm_penalty_beta=float(comm_penalty_beta),
            aux_contract=self.aux_contract,
            allow_untrained_heads=bool(allow_untrained_heads),
            private_scores=predictions.get("private_scores"),
            private_column_semantic=(
                None
                if memory_off or history_data is None
                else history_data.get("private_column_semantic")
            ),
            public_keep_identity=public_keep_identity,
            physical_switch_keep_match_contract=getattr(
                self.model, "physical_switch_keep_match_contract", None
            ),
            physical_switch_public_keep_input_contract=getattr(
                self.model, "physical_switch_public_keep_input_contract", None
            ),
        )
        explanations = build_assignment_consequence_explanations(
            decoded.get("active_assignments", decoded["assignments"]),
            valid,
            robot_names=names,
            frontier_xys=frontiers,
            aux_predictions=predictions.get("aux_predictions") or {},
            aux_contract=self.aux_contract,
            validated_heads=validated_heads,
            scores=decoded["effective_scores"],
            score_decomposition=predictions.get("score_decomposition"),
            audit_group_id=audit_group_id,
            selection_attribution=(
                "outcome_decomposed_score_before_hungarian"
                if predictions.get("score_decomposition") is not None
                and float(switch_penalty_alpha) == 0.0
                and not bool(switch_advantage_enabled)
                and float(comm_penalty_beta) == 0.0
                and predictions.get("private_scores") is None
                else "audit_only_not_causal"
            ),
        )
        return {
            "assignments": decoded["assignments"],
            "active_assignments": decoded.get("active_assignments", {}),
            "private_assignments": decoded.get("private_assignments", {}),
            "execution_targets": decoded.get("execution_targets", {}),
            "decoder": {
                "switch_penalty_applied": bool(
                    decoded.get("switch_penalty_applied", False)
                ),
                "switch_head_available": bool(
                    decoded.get("switch_head_available", False)
                ),
                "switch_advantage_head_available": bool(
                    decoded.get("switch_advantage_head_available", False)
                ),
            },
            "consequence_explanations": explanations,
        }

    @torch.no_grad()
    def score(
        self,
        graph_data: Any,
        robot_idx: int,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Compatibility helper returning one robot's score row."""
        scores = self.score_matrix(graph_data, history_data=history_data)
        return scores[robot_idx]

    @torch.no_grad()
    def select_frontier(
        self,
        graph_data: Any,
        robot_idx: int,
        history_data: Optional[Dict[str, Any]] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        scores = self.score(graph_data, robot_idx, history_data=history_data)
        if action_mask is not None:
            row_mask = action_mask[robot_idx] if getattr(action_mask, "ndim", 1) == 2 else action_mask
            scores = scores.copy()
            scores[~row_mask] = -np.inf
        if scores.size == 0:
            return -1
        return int(np.argmax(scores))
