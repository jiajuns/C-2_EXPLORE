"""Path-aware evidence encoding and pair refinement blocks."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import torch
import torch.nn as nn

from graph_scorer.path_features import PATH_SCALAR_FEATURE_DIM, SEGMENT_FEATURE_DIM


class PathEvidenceEncoder(nn.Module):
    """Encode scalar-first path evidence into a per-robot context embedding."""

    def __init__(self, config=None, d_model: int = 128, d_scalar: int = PATH_SCALAR_FEATURE_DIM, d_segment: int = SEGMENT_FEATURE_DIM):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}

        self.d_model = int(model_cfg.get("d_path_context", model_cfg.get("d_path", d_model)))
        self.d_scalar = int(model_cfg.get("d_path_scalar", d_scalar))
        self.d_segment = int(model_cfg.get("d_path_segment", d_segment))

        self.scalar_proj = nn.Sequential(
            nn.Linear(self.d_scalar, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.segment_proj = nn.Sequential(
            nn.Linear(self.d_segment, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.output_norm = nn.LayerNorm(self.d_model)

    def forward(self, path_data: Dict[str, Any]) -> torch.Tensor:
        if not isinstance(path_data, dict):
            raise TypeError("path_data must be a dict")

        if path_data.get("path_scalar_features") is not None:
            return self._candidate_evidence(path_data)

        robot_paths = path_data.get("robot_paths")
        if isinstance(robot_paths, list) and robot_paths:
            num_robots = len(robot_paths)
        else:
            num_robots = self._infer_num_robots(path_data)

        # Runtime histories are assembled on CPU even when the scorer is on
        # CUDA.  Move inputs before the first projection; moving only the
        # encoded output is too late for Linear/LayerNorm parameter devices.
        parameter = self.scalar_proj[0].weight
        device = parameter.device
        dtype = parameter.dtype
        scalar_features = torch.stack(
            [
                self._expand_scalar(path_data.get("path_length_norm"), num_robots, device, dtype),
                self._expand_scalar(path_data.get("visited_region_count_norm"), num_robots, device, dtype),
                self._expand_scalar(path_data.get("trajectory_point_count_norm"), num_robots, device, dtype),
                self._expand_scalar(path_data.get("segment_coverage_norm"), num_robots, device, dtype),
            ],
            dim=-1,
        )
        scalar_features = self._fit_last_dim(scalar_features, self.d_scalar)

        scalar_emb = self.scalar_proj(scalar_features)
        segment_emb = self._segment_context(path_data, num_robots, device, dtype)
        return self.output_norm(scalar_emb + segment_emb)

    def _candidate_evidence(self, path_data: Dict[str, Any]) -> torch.Tensor:
        parameter = self.scalar_proj[0].weight
        scalar = self._first_tensor(path_data["path_scalar_features"]).to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        if scalar.dim() != 3:
            raise ValueError("path_scalar_features must have shape [N, M, D]")
        device = scalar.device
        dtype = scalar.dtype
        scalar = self._fit_last_dim(scalar, self.d_scalar)
        scalar_emb = self.scalar_proj(scalar)

        segment_features = path_data.get("path_segment_features")
        if segment_features is None:
            segment_emb = torch.zeros_like(scalar_emb)
        else:
            segments = self._first_tensor(segment_features).to(device=device, dtype=dtype)
            if segments.dim() != 4:
                raise ValueError("path_segment_features must have shape [N, M, S, D]")
            if tuple(segments.shape[:2]) != tuple(scalar.shape[:2]):
                raise ValueError("path_segment_features [N, M] must match path_scalar_features")
            segments = self._fit_last_dim(segments, self.d_segment)
            projected = self.segment_proj(segments)
            mask = path_data.get("path_segment_mask")
            if mask is None:
                mask_t = torch.ones(segments.shape[:3], dtype=torch.bool, device=device)
            else:
                mask_t = self._first_tensor(mask).to(device=device, dtype=torch.bool)
                if tuple(mask_t.shape) != tuple(segments.shape[:3]):
                    raise ValueError("path_segment_mask must match path_segment_features [N, M, S]")
            mask_f = mask_t.unsqueeze(-1).to(dtype=projected.dtype)
            summed = (projected * mask_f).sum(dim=2)
            counts = mask_f.sum(dim=2).clamp_min(1.0)
            segment_emb = summed / counts
            segment_emb = torch.where(mask_t.any(dim=2, keepdim=True), segment_emb, torch.zeros_like(segment_emb))

        return self.output_norm(scalar_emb + segment_emb)

    def _segment_context(
        self,
        path_data: Dict[str, Any],
        num_robots: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if num_robots == 0:
            return torch.empty((0, self.d_model), device=device, dtype=dtype)

        segment_tokens = path_data.get("segment_tokens")
        segment_mask = path_data.get("segment_mask")
        if segment_tokens is not None:
            tokens = self._as_tensor(segment_tokens, device=device, dtype=dtype)
            mask = self._as_bool_tensor(segment_mask, device=device) if segment_mask is not None else None
            return self._encode_segment_tokens(tokens, mask, num_robots, device, dtype)

        robot_paths = path_data.get("robot_paths")
        if isinstance(robot_paths, list) and robot_paths:
            per_robot: list[torch.Tensor] = []
            for robot_path in robot_paths:
                tokens = robot_path.get("segment_tokens", robot_path.get("segment_features"))
                mask = robot_path.get("segment_mask")
                if tokens is None:
                    per_robot.append(torch.zeros(self.d_model, device=device, dtype=dtype))
                    continue
                token_tensor = self._as_tensor(tokens, device=device, dtype=dtype)
                mask_tensor = self._as_bool_tensor(mask, device=device) if mask is not None else None
                per_robot.append(self._encode_single_segment_sequence(token_tensor, mask_tensor))
            return torch.stack(per_robot, dim=0)

        return torch.zeros((num_robots, self.d_model), device=device, dtype=dtype)

    def _encode_segment_tokens(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor],
        num_robots: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0)
        if tokens.dim() != 3:
            raise ValueError("segment_tokens must have shape [N, S, D] or [S, D]")
        if tokens.size(-1) != self.d_segment:
            raise ValueError(f"segment_tokens last dim {tokens.size(-1)} != expected {self.d_segment}")

        if tokens.size(0) != num_robots:
            fitted = tokens.new_zeros((num_robots, tokens.size(1), self.d_segment))
            n = min(num_robots, tokens.size(0))
            fitted[:n] = tokens[:n]
            tokens = fitted

        if mask is None:
            mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=device)
        else:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            mask = mask.to(device=device, dtype=torch.bool)
            if mask.size(0) != num_robots:
                fitted_mask = torch.zeros((num_robots, mask.size(1)), dtype=torch.bool, device=device)
                n = min(num_robots, mask.size(0))
                fitted_mask[:n] = mask[:n]
                mask = fitted_mask
            if mask.size(1) != tokens.size(1):
                fitted_mask = torch.zeros((mask.size(0), tokens.size(1)), dtype=torch.bool, device=device)
                n = min(mask.size(1), tokens.size(1))
                fitted_mask[:, :n] = mask[:, :n]
                mask = fitted_mask

        flat = self.segment_proj(tokens)
        mask_f = mask.unsqueeze(-1).to(dtype=flat.dtype)
        summed = (flat * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp_min(1.0)
        pooled = summed / counts
        pooled = torch.where(mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
        return pooled

    def _encode_single_segment_sequence(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.dim() != 2:
            raise ValueError("segment_features must have shape [S, D] or [D]")
        if tokens.size(-1) != self.d_segment:
            raise ValueError(f"segment_features last dim {tokens.size(-1)} != expected {self.d_segment}")

        if mask is None:
            mask = torch.ones(tokens.size(0), dtype=torch.bool, device=tokens.device)
        else:
            mask = mask.to(device=tokens.device, dtype=torch.bool)
            if mask.dim() != 1:
                raise ValueError("segment_mask must have shape [S]")
            if mask.size(0) != tokens.size(0):
                fitted = torch.zeros(tokens.size(0), dtype=torch.bool, device=tokens.device)
                n = min(mask.size(0), tokens.size(0))
                fitted[:n] = mask[:n]
                mask = fitted

        projected = self.segment_proj(tokens)
        if not mask.any():
            return torch.zeros(self.d_model, device=tokens.device, dtype=projected.dtype)
        valid = projected[mask]
        return valid.mean(dim=0)

    def _infer_num_robots(self, path_data: Dict[str, Any]) -> int:
        for key in ("path_length_norm", "visited_region_count_norm", "trajectory_point_count_norm", "segment_coverage_norm"):
            value = path_data.get(key)
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    continue
                return int(value.shape[0])
            if isinstance(value, (list, tuple)):
                return len(value)
        robot_names = path_data.get("robot_names")
        if isinstance(robot_names, list):
            return len(robot_names)
        robot_paths = path_data.get("robot_paths")
        if isinstance(robot_paths, list):
            return len(robot_paths)
        return 1

    def _infer_device(self, path_data: Dict[str, Any]) -> torch.device:
        for value in path_data.values():
            if isinstance(value, torch.Tensor):
                return value.device
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, torch.Tensor):
                        return item.device
                    if isinstance(item, dict):
                        for nested in item.values():
                            if isinstance(nested, torch.Tensor):
                                return nested.device
        return torch.device("cpu")

    def _expand_scalar(
        self,
        value: Any,
        num_robots: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if value is None:
            return torch.zeros(num_robots, device=device, dtype=dtype)
        tensor = self._as_tensor(value, device=device, dtype=dtype).reshape(-1)
        if tensor.numel() == 1:
            return tensor.expand(num_robots)
        if tensor.numel() != num_robots:
            fitted = torch.zeros(num_robots, device=device, dtype=dtype)
            n = min(num_robots, tensor.numel())
            fitted[:n] = tensor[:n]
            return fitted
        return tensor

    def _fit_last_dim(self, tensor: torch.Tensor, width: int) -> torch.Tensor:
        if tensor.size(-1) == width:
            return tensor
        fitted = tensor.new_zeros((*tensor.shape[:-1], width))
        n = min(width, tensor.size(-1))
        fitted[..., :n] = tensor[..., :n]
        return fitted

    def _first_tensor(self, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        return torch.as_tensor(value)

    def _as_tensor(self, value: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=dtype)
        return torch.as_tensor(value, device=device, dtype=dtype)

    def _as_bool_tensor(self, value: Any, device: torch.device) -> torch.Tensor:
        if value is None:
            return torch.empty(0, dtype=torch.bool, device=device)
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=torch.bool)
        return torch.as_tensor(value, device=device, dtype=torch.bool)


class PathRefinementBlock(nn.Module):
    """Condition pair features on path evidence with a residual refinement."""

    def __init__(self, d_pair: int = 128, d_path: int = 128, dropout: float = 0.1):
        super().__init__()
        self.d_pair = int(d_pair)
        self.d_path = int(d_path)
        self.path_proj = nn.Linear(self.d_path, self.d_pair)
        self.net = nn.Sequential(
            nn.Linear(self.d_pair * 2, self.d_pair),
            nn.LayerNorm(self.d_pair),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_pair, self.d_pair),
        )
        self.output_norm = nn.LayerNorm(self.d_pair)

    def forward(self, pair_emb: torch.Tensor, path_emb: Optional[torch.Tensor]) -> torch.Tensor:
        if pair_emb.dim() != 3:
            raise ValueError("pair_emb must have shape [N, M, D]")
        if path_emb is None:
            return pair_emb
        if path_emb.dim() not in (2, 3):
            raise ValueError("path_emb must have shape [N, D] or [N, M, D]")
        if pair_emb.size(0) != path_emb.size(0):
            raise ValueError("pair_emb and path_emb batch sizes must match")

        if pair_emb.numel() == 0:
            return pair_emb

        if path_emb.dim() == 2:
            path_context = self.path_proj(path_emb).unsqueeze(1).expand(-1, pair_emb.size(1), -1)
        else:
            if path_emb.size(1) != pair_emb.size(1):
                raise ValueError("candidate path_emb frontier dimension must match pair_emb")
            path_context = self.path_proj(path_emb)
        refined = self.net(torch.cat([pair_emb, path_context], dim=-1))
        return self.output_norm(pair_emb + refined)
