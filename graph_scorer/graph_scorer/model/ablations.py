"""Auditable architecture ablations for :class:`CollaborativeScorer`.

The ablation contract intentionally lives outside the main scorer so the
baseline forward path stays easy to compare with the experimental arms.  All
switches are opt-in and may be composed, although the normal experiment uses
one switch at a time.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv

from .aux_features import (
    AUX_EDGE_DIM,
    AUX_PAIR_FEATURE_DIM,
    AUX_PAIR_FEATURE_DIM_MEMORYLESS,
    AUX_RESOURCE_SLICE,
    DISTANCE_TO_BASE_DIM,
    SWITCH_FEATURE_DIM,
)
from .encoder import RobotSelfAttention


ABLATION_SCHEMA = "collaborative_scorer_ablation.v1"


@dataclass(frozen=True)
class ScorerAblation:
    """Resolved, immutable switches used by both training and inference."""

    disable_future_world_tokens: bool = False
    use_homogeneous_graph: bool = False
    disable_memory: bool = False

    @property
    def active_names(self) -> Tuple[str, ...]:
        names = []
        if self.disable_future_world_tokens:
            names.append("future_world_tokens_off")
        if self.use_homogeneous_graph:
            names.append("homogeneous_graph")
        if self.disable_memory:
            names.append("memory_off")
        return tuple(names)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": ABLATION_SCHEMA,
            "disable_future_world_tokens": self.disable_future_world_tokens,
            "use_homogeneous_graph": self.use_homogeneous_graph,
            "disable_memory": self.disable_memory,
            "active_names": list(self.active_names),
        }


def _strict_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"ablation.{name} must be boolean")
    return value


def resolve_scorer_ablation(config: Optional[Mapping[str, Any]]) -> ScorerAblation:
    """Parse the top-level ablation section and reject misspelled fields."""

    if config is None:
        return ScorerAblation()
    if not isinstance(config, Mapping):
        raise TypeError("scorer config must be a mapping")
    raw = config.get("ablation")
    if raw is None:
        return ScorerAblation()
    if not isinstance(raw, Mapping):
        raise ValueError("ablation must be a mapping")
    allowed = {
        "schema",
        "disable_future_world_tokens",
        "use_homogeneous_graph",
        "disable_memory",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown ablation fields: {unknown}")
    schema = raw.get("schema", ABLATION_SCHEMA)
    if str(schema) != ABLATION_SCHEMA:
        raise ValueError(
            f"ablation.schema must be {ABLATION_SCHEMA!r}, got {schema!r}"
        )
    return ScorerAblation(
        disable_future_world_tokens=_strict_bool(
            raw.get("disable_future_world_tokens", False),
            name="disable_future_world_tokens",
        ),
        use_homogeneous_graph=_strict_bool(
            raw.get("use_homogeneous_graph", False),
            name="use_homogeneous_graph",
        ),
        disable_memory=_strict_bool(
            raw.get("disable_memory", False),
            name="disable_memory",
        ),
    )


def apply_scorer_ablation_config(
    config: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return a copied config with all derived ablation overrides recorded.

    This helper is idempotent.  Training config loaders call it so checkpoint
    metadata contains the effective gates/losses, while ``CollaborativeScorer``
    calls it again to make direct construction from raw YAML equally safe.
    """

    effective: Dict[str, Any] = copy.deepcopy(dict(config or {}))
    ablation = resolve_scorer_ablation(effective)
    model_cfg = effective.setdefault("model", {})
    if not isinstance(model_cfg, dict):
        raise ValueError("model config must be a mapping")

    if ablation.disable_future_world_tokens:
        # Hard semantic gate: semantic patches, masks and decoded semantic K/V
        # cannot affect either completion readouts or world attention.
        model_cfg["spatial_completion_g_sem"] = 0.0
        arm = model_cfg.get("spatial_completion_arm")
        if arm in {"full", "shuffled", "mask_view_count_only"}:
            # Those protocol names all require g_sem=1.  With the other visual
            # gates unchanged, "feature" is the exact registered semantic-off
            # arm and keeps arm validation honest.
            if all(
                float(model_cfg.get(name, default)) == default
                for name, default in (
                    ("spatial_completion_g_map", 1.0),
                    ("spatial_completion_g_vis", 1.0),
                    ("spatial_completion_g_depth", 1.0),
                    ("spatial_completion_g_feat", 1.0),
                )
            ):
                model_cfg["spatial_completion_arm"] = "feature"
            else:
                model_cfg["spatial_completion_arm"] = None
        spatial_loss = effective.setdefault("spatial_loss_weights", {})
        if not isinstance(spatial_loss, dict):
            raise ValueError("spatial_loss_weights must be a mapping")
        spatial_loss["semantic"] = 0.0

    if ablation.disable_memory:
        # These settings also make the effective config self-describing for
        # scripts which inspect YAML without constructing the model.
        model_cfg["path_refinement_enabled"] = False
        model_cfg["path_aux_features_enabled"] = False
        model_cfg["graph_use_visited_nodes"] = False
        model_cfg["opportunity_visibility_input"] = False
        model_cfg["comm_residual_geometry_input"] = False
        # A full v10 base explicitly records the 28-D path-aware width.  Once
        # path scalars/topology and the three history-derived switch columns
        # are removed, keeping that override would leave dead parameters.
        model_cfg["d_aux_pair_features"] = AUX_PAIR_FEATURE_DIM_MEMORYLESS
        active_aux_heads = model_cfg.get("active_aux_heads")
        if isinstance(active_aux_heads, (list, tuple)):
            incompatible = sorted(
                {"physical_switch", "travel_cost_residual"}
                & {str(name) for name in active_aux_heads}
            )
            if incompatible:
                raise ValueError(
                    "memory ablation forbids path-dependent auxiliary heads: "
                    f"{incompatible}"
                )
        if bool(model_cfg.get("opportunity_visibility_residual_output", False)):
            raise ValueError(
                "memory ablation forbids opportunity visibility-residual output"
            )

    return effective


# Sequential memory and topology path evidence are removed in the memory arm.
# Snapshot-level current observations (world belief, current resources, map
# bounds and non-path candidate raster content) remain available.
_MEMORY_HISTORY_KEYS = frozenset(
    {
        "history_states",
        "states",
        "history_mask",
        "mask",
        "history_target_xy",
        "history_target_present",
        "history_target_changed",
        "path_data",
        "gain_path_visibility",
        "comm_path_geometry",
        "travel_cost_astar_m",
        "spatial_path_tube_mask",
        "gain_path_patch_anchor_grid",
    }
)


def memoryless_history_view(history_data: Optional[Any]) -> Optional[Any]:
    """Strip temporal/path payloads without copying large snapshot tensors."""

    if history_data is None:
        return None
    if isinstance(history_data, torch.Tensor):
        return None
    if not isinstance(history_data, Mapping):
        return history_data
    return {
        key: value
        for key, value in history_data.items()
        if key not in _MEMORY_HISTORY_KEYS
        and not str(key).startswith("history_")
    }


def memoryless_graph_view(graph_data: HeteroData) -> HeteroData:
    """Remove visited topology and its denormalized long-term-memory fields.

    Historical datasets store a few summaries derived from ``visited`` nodes
    directly inside robot/frontier feature vectors.  Merely disabling visited
    message passing therefore does not make the score invariant to that
    memory.  Return a cloned, sanitized graph so callers' cached samples are
    never mutated.
    """

    if not isinstance(graph_data, HeteroData):
        raise TypeError("memory ablation requires a HeteroData graph")
    view = graph_data.clone()
    for edge_type in tuple(view.edge_types):
        if "visited" in (edge_type[0], edge_type[2]):
            del view[edge_type]
    if "visited" in view.node_types:
        del view["visited"]

    robot_x = view.x_dict.get("robot")
    if robot_x is not None and robot_x.dim() == 2 and robot_x.size(1) > 12:
        robot_x = robot_x.clone()
        # min_visited_dist
        robot_x[:, 12] = 0.0
        view["robot"].x = robot_x

    frontier_x = view.x_dict.get("frontier")
    if frontier_x is not None and frontier_x.dim() == 2:
        visited_columns = (12, 13, 17, 18)
        present = [index for index in visited_columns if index < frontier_x.size(1)]
        if present:
            frontier_x = frontier_x.clone()
            frontier_x[:, present] = 0.0
            view["frontier"].x = frontier_x
    return view


def memoryless_gain_patch_view(value: Any) -> torch.Tensor:
    """Remove path channels and express the raster around the frontier."""

    patch = torch.as_tensor(value)
    if patch.dim() != 5:
        return patch
    sanitized = patch.clone()
    # consequence_features.GAIN_PATH_PATCH_CHANNELS: 4 is visibility pooled
    # along future scan poses, 5 is the truncated belief-A* path and 7 is the
    # sequence of future scan positions.  All three are path/future-derived.
    for channel in (4, 5, 7):
        if channel < sanitized.size(2):
            sanitized[:, :, channel] = 0
    if sanitized.size(2) <= 8:
        return sanitized

    # Collected Gain patches are historically centred on the truncated path
    # endpoint.  Channel 8 is the frontier marker; translate every channel so
    # that marker is at the raster centre, without wraparound.  This removes
    # the otherwise implicit endpoint-to-frontier path displacement.
    flat = sanitized.flatten(0, 1)
    recentered, _ = _recenter_rasters_by_frontier_marker(
        flat, flat[:, 8]
    )
    return recentered.reshape_as(sanitized)


def _recenter_rasters_by_frontier_marker(
    rasters: torch.Tensor, marker: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Translate a raster batch without GPU-synchronizing Python loops."""

    value = torch.as_tensor(rasters)
    marker_value = torch.as_tensor(marker, device=value.device)
    if value.dim() != 4 or marker_value.dim() != 3:
        raise ValueError("recentring requires [B,C,H,W] rasters and [B,H,W] marker")
    if (
        int(value.size(0)) != int(marker_value.size(0))
        or tuple(value.shape[-2:]) != tuple(marker_value.shape[-2:])
    ):
        raise ValueError("recentring marker must align with raster batch")
    batch, channels, height, width = map(int, value.shape)
    if batch == 0:
        return value.clone(), torch.empty(0, dtype=torch.bool, device=value.device)
    marker_flat = marker_value.reshape(batch, -1)
    has_marker = (marker_flat > 0).any(dim=1)
    marker_index = marker_flat.argmax(dim=1)
    marker_y = torch.div(marker_index, width, rounding_mode="floor")
    marker_x = marker_index.remainder(width)
    shift_y = torch.where(
        has_marker,
        torch.full_like(marker_y, height // 2) - marker_y,
        torch.zeros_like(marker_y),
    )
    shift_x = torch.where(
        has_marker,
        torch.full_like(marker_x, width // 2) - marker_x,
        torch.zeros_like(marker_x),
    )
    # Output(dst) = input(dst - shift).  Gather clamped indices, then mask
    # out-of-bounds positions so translation never wraps around.
    source_y = (
        torch.arange(height, device=value.device).view(1, height, 1)
        - shift_y.view(batch, 1, 1)
    ).expand(batch, height, width)
    source_x = (
        torch.arange(width, device=value.device).view(1, 1, width)
        - shift_x.view(batch, 1, 1)
    ).expand(batch, height, width)
    valid = (
        (source_y >= 0)
        & (source_y < height)
        & (source_x >= 0)
        & (source_x < width)
        & has_marker.view(batch, 1, 1)
    )
    linear = (
        source_y.clamp(0, height - 1) * width
        + source_x.clamp(0, width - 1)
    ).reshape(batch, 1, height * width)
    gathered = value.reshape(batch, channels, height * width).gather(
        2, linear.expand(batch, channels, height * width)
    )
    translated = gathered.reshape(batch, channels, height, width)
    translated = translated * valid.unsqueeze(1).to(dtype=translated.dtype)
    return translated, has_marker


def memoryless_gain_discovery_target_view(
    counts: Any,
    *,
    source_patch: Any,
    pair_mask: Any,
    total_opened: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recenter Gain/Discovery labels exactly like the sanitized input.

    Existing datasets rasterized both the causal input and branch-only label
    around a truncated A* endpoint.  Translating only the input silently
    misaligns per-pixel supervision.  Apply the identical integer-bin
    translation to the count label and fail closed for a pair if translation
    crops any opened cell.  No missing motion or label pixels are fabricated.
    """

    raw_counts = torch.as_tensor(counts)
    patch = torch.as_tensor(source_patch, device=raw_counts.device)
    mask = torch.as_tensor(
        pair_mask, dtype=torch.bool, device=raw_counts.device
    ).clone()
    totals = torch.as_tensor(total_opened, device=raw_counts.device).clone()
    if patch.dim() != 5 or raw_counts.dim() != 4:
        raise ValueError(
            "memoryless Gain input/counts must be [N,M,C,H,W]/[N,M,H,W]"
        )
    if tuple(patch.shape[:2]) != tuple(raw_counts.shape[:2]) or tuple(
        patch.shape[-2:]
    ) != tuple(raw_counts.shape[-2:]):
        raise ValueError("memoryless Gain input/counts must share pair/raster axes")
    if tuple(mask.shape) != tuple(raw_counts.shape[:2]) or tuple(
        totals.shape
    ) != tuple(raw_counts.shape[:2]):
        raise ValueError("memoryless Gain mask/totals must match pair axes")
    if patch.size(2) <= 8:
        raise ValueError("memoryless Gain recentering requires frontier channel 8")

    n, m, height, width = (
        int(raw_counts.size(0)),
        int(raw_counts.size(1)),
        int(raw_counts.size(2)),
        int(raw_counts.size(3)),
    )
    flat_counts = raw_counts.reshape(n * m, 1, height, width)
    flat_marker = patch[:, :, 8].reshape(n * m, height, width)
    translated_flat, has_marker = _recenter_rasters_by_frontier_marker(
        flat_counts, flat_marker
    )
    translated = translated_flat.reshape_as(raw_counts)
    captured = translated.reshape(n * m, -1).to(torch.int64).sum(dim=1)
    expected = totals.reshape(-1).to(torch.int64)
    mask = mask & has_marker.reshape(n, m) & (captured == expected).reshape(n, m)
    return translated, mask, totals


def memoryless_aux_pair_feature_view(features: Any) -> torch.Tensor:
    """Drop the three history-derived switch columns from the 16-D layout."""

    value = torch.as_tensor(features)
    if int(value.size(-1)) != AUX_PAIR_FEATURE_DIM:
        raise ValueError(
            "memoryless auxiliary feature conversion requires the canonical "
            f"{AUX_PAIR_FEATURE_DIM}-D non-path layout"
        )
    resource_end = AUX_EDGE_DIM + (
        AUX_RESOURCE_SLICE.stop - AUX_RESOURCE_SLICE.start
    )
    distance_index = resource_end + SWITCH_FEATURE_DIM
    if distance_index + DISTANCE_TO_BASE_DIM != AUX_PAIR_FEATURE_DIM:
        raise RuntimeError("canonical auxiliary feature layout drifted")
    result = torch.cat(
        (
            value[..., :resource_end],
            value[
                ...,
                distance_index : distance_index + DISTANCE_TO_BASE_DIM,
            ],
        ),
        dim=-1,
    )
    if int(result.size(-1)) != AUX_PAIR_FEATURE_DIM_MEMORYLESS:
        raise RuntimeError("memoryless auxiliary feature width drifted")
    return result


def memoryless_frontier_anchor_view(
    history_data: Optional[Any], graph_data: HeteroData
) -> Optional[Any]:
    """Replace path-endpoint spatial anchors with frontier-centred anchors."""

    if not isinstance(history_data, Mapping):
        return history_data
    if history_data.get("spatial_completion_inputs") is not None:
        if history_data.get(
            "spatial_completion_inputs_frontier_centered", False
        ) is not True:
            raise ValueError(
                "memory ablation requires pre-cropped spatial inputs to "
                "declare spatial_completion_inputs_frontier_centered=true"
            )
        # Path-tube channels are still removed later by CollaborativeScorer.
        return history_data
    snapshot = history_data.get(
        "visual_world_belief", history_data.get("semantic_belief")
    )
    if not isinstance(snapshot, Mapping):
        return history_data
    anchors = memoryless_frontier_anchor_grid(history_data, graph_data)
    view = dict(history_data)
    view["spatial_patch_anchor_grid"] = anchors
    return view


def memoryless_frontier_anchor_grid(
    history_data: Mapping[str, Any], graph_data: HeteroData
) -> torch.Tensor:
    """Derive the sole legal memory-off crop frame from current frontier xy."""

    snapshot = history_data.get(
        "visual_world_belief", history_data.get("semantic_belief")
    )
    if not isinstance(snapshot, Mapping):
        raise ValueError("memoryless frontier anchors require a world belief")
    robot_x = graph_data.x_dict.get("robot")
    frontier_x = graph_data.x_dict.get("frontier")
    if robot_x is None or frontier_x is None:
        raise ValueError("memoryless frontier anchors require robot/frontier nodes")
    if frontier_x.numel() == 0:
        return torch.empty(
            (int(robot_x.size(0)), 0, 2),
            dtype=torch.long,
            device=frontier_x.device,
        )
    if frontier_x.dim() != 2 or frontier_x.size(1) < 2:
        raise ValueError("memoryless frontier anchors require frontier xy features")

    resolution = float(snapshot.get("map_resolution_m", 0.0))
    origin = tuple(float(value) for value in snapshot.get("map_origin_xy", ()))
    map_shape = tuple(int(value) for value in snapshot.get("map_shape", ()))
    if resolution <= 0.0 or len(origin) != 2 or len(map_shape) != 2:
        raise ValueError("memoryless frontier anchors require world-belief geometry")
    bounds = history_data.get("map_bounds_xy")
    try:
        if bounds is None:
            x_min, y_min = origin
            x_max = x_min + map_shape[1] * resolution
            y_max = y_min + map_shape[0] * resolution
        else:
            flat = list(bounds)
            if len(flat) == 2:
                (x_min, x_max), (y_min, y_max) = flat
            elif len(flat) == 4:
                x_min, x_max, y_min, y_max = flat
            else:
                raise ValueError
            x_min, x_max = float(x_min), float(x_max)
            y_min, y_max = float(y_min), float(y_max)
    except Exception as exc:
        raise ValueError("memoryless frontier anchors require valid map bounds") from exc
    normalized = frontier_x[:, :2].to(dtype=torch.float32)
    world_x = float(x_min) + normalized[:, 0] * max(float(x_max) - float(x_min), 1.0e-6)
    world_y = float(y_min) + normalized[:, 1] * max(float(y_max) - float(y_min), 1.0e-6)
    frontier_grid = torch.stack(
        (
            torch.round((world_x - origin[0]) / resolution),
            torch.round((world_y - origin[1]) / resolution),
        ),
        dim=-1,
    ).to(dtype=torch.long)
    anchors = frontier_grid.unsqueeze(0).expand(int(robot_x.size(0)), -1, -1)
    return anchors


class CurrentRobotContextEncoder(nn.Module):
    """Memory-free replacement for the history Transformer.

    The current robot graph embedding remains a legal decision-time input.  A
    learned projection preserves the temporal-context interface expected by
    the frontier-set cross-attention without introducing a sequence token or
    positional embedding.
    """

    def __init__(self, d_robot: int, d_context: int) -> None:
        super().__init__()
        self.d_robot = int(d_robot)
        self.d_model = int(d_context)
        if min(self.d_robot, self.d_model) <= 0:
            raise ValueError("current robot context dimensions must be positive")
        self.projection = nn.Sequential(
            nn.Linear(self.d_robot, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

    def forward(self, robot_embeddings: torch.Tensor) -> torch.Tensor:
        if robot_embeddings.dim() != 2 or int(robot_embeddings.size(-1)) != self.d_robot:
            raise ValueError("robot_embeddings must have shape [N,d_robot]")
        return self.projection(robot_embeddings)


class HomogeneousGraphFloorEncoder(nn.Module):
    """Shared-node, shared-edge encoder for the heterogeneous-graph ablation.

    Raw robot/frontier/visited vectors are right-padded to one width.  All
    typed edges are offset into one COO graph and their attributes are padded
    to one width.  Neither node-type embeddings nor relation IDs are supplied
    to the two shared GATv2 layers.  Type-specific output projections exist
    only to preserve the scorer's historical ``128/64/32`` interface.
    """

    _NODE_ORDER = ("robot", "frontier", "visited")

    def __init__(self, config=None, dropout: float = 0.1, num_heads: int = 4):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        self.d_robot = int(model_cfg.get("d_robot", 128))
        self.d_frontier = int(model_cfg.get("d_frontier", 64))
        self.d_visited = int(model_cfg.get("d_visited", 32))
        self.d_message = int(model_cfg.get("d_message", 64))
        self.raw_robot = int(model_cfg.get("raw_robot", 23))
        self.raw_frontier = int(
            model_cfg.get("raw_frontier", model_cfg.get("frontier_feature_dim", 9))
        )
        self.raw_visited = int(model_cfg.get("raw_visited", 14))
        self.use_visited_nodes = bool(model_cfg.get("graph_use_visited_nodes", True))
        self.raw_width = max(self.raw_robot, self.raw_frontier, self.raw_visited)
        self.edge_width = int(model_cfg.get("homogeneous_edge_dim", 12))
        num_heads = int(model_cfg.get("num_heads", num_heads))
        dropout = float(model_cfg.get("dropout", dropout))
        if self.d_message % num_heads != 0:
            raise ValueError("homogeneous d_message must be divisible by num_heads")
        if self.edge_width <= 0:
            raise ValueError("homogeneous_edge_dim must be positive")

        self.shared_node_encoder = nn.Sequential(
            nn.Linear(self.raw_width, self.d_message),
            nn.ReLU(),
            nn.Linear(self.d_message, self.d_message),
        )
        conv_kwargs = {
            "in_channels": self.d_message,
            "out_channels": self.d_message // num_heads,
            "heads": num_heads,
            "edge_dim": self.edge_width,
            "add_self_loops": False,
            "dropout": dropout,
        }
        self.conv1 = GATv2Conv(**conv_kwargs)
        self.conv2 = GATv2Conv(**conv_kwargs)
        self.norm1 = nn.LayerNorm(self.d_message)
        self.norm2 = nn.LayerNorm(self.d_message)
        self.dropout = nn.Dropout(dropout)
        self.robot_output = nn.Linear(self.d_message, self.d_robot)
        self.frontier_output = nn.Linear(self.d_message, self.d_frontier)
        self.visited_output = (
            nn.Linear(self.d_message, self.d_visited)
            if self.use_visited_nodes
            else None
        )
        self.robot_self_attention = RobotSelfAttention(
            self.d_robot,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(self, graph_data: HeteroData):
        # The scorer's fusion neck currently forms an all-robots x
        # all-frontiers matrix.  A multi-graph PyG Batch would therefore make
        # illegal cross-sample pairs.  Fail closed until ragged/block-diagonal
        # scorer batching is implemented.
        num_graphs = getattr(graph_data, "num_graphs", None)
        if num_graphs is not None and int(num_graphs) > 1:
            raise ValueError(
                "homogeneous scorer does not support multi-graph PyG Batch"
            )
        for node_type in self._NODE_ORDER:
            if node_type not in graph_data.node_types:
                continue
            batch = getattr(graph_data[node_type], "batch", None)
            if batch is not None and batch.numel() > 0 and int(batch.max()) > 0:
                raise ValueError(
                    "homogeneous scorer does not support multi-graph PyG Batch"
                )
        node_types = (
            self._NODE_ORDER
            if self.use_visited_nodes
            else self._NODE_ORDER[:2]
        )
        raw_by_type = []
        counts: Dict[str, int] = {}
        offsets: Dict[str, int] = {}
        device, dtype = self._device_dtype(graph_data)
        offset = 0
        expected_widths = {
            "robot": self.raw_robot,
            "frontier": self.raw_frontier,
            "visited": self.raw_visited,
        }
        for node_type in node_types:
            value = graph_data.x_dict.get(node_type)
            if value is None:
                value = torch.empty((0, expected_widths[node_type]), device=device, dtype=dtype)
            if value.dim() != 2 or int(value.size(-1)) != expected_widths[node_type]:
                raise ValueError(
                    f"{node_type} feature width must be {expected_widths[node_type]}, "
                    f"got {tuple(value.shape)}"
                )
            value = value.to(device=device, dtype=dtype)
            padded = value.new_zeros((value.size(0), self.raw_width))
            padded[:, : value.size(1)] = value
            offsets[node_type] = offset
            counts[node_type] = int(value.size(0))
            offset += counts[node_type]
            raw_by_type.append(padded)

        if offset == 0:
            return (
                torch.empty((0, self.d_robot), device=device, dtype=dtype),
                torch.empty((0, self.d_frontier), device=device, dtype=dtype),
                torch.empty((0, self.d_visited), device=device, dtype=dtype),
            )
        raw = torch.cat(raw_by_type, dim=0)
        edge_index, edge_attr = self._collapse_edges(
            graph_data,
            offsets=offsets,
            counts=counts,
            device=device,
            dtype=dtype,
        )
        hidden = self.shared_node_encoder(raw)
        update = F.elu(self.conv1(hidden, edge_index, edge_attr))
        hidden = self.norm1(hidden + self.dropout(update))
        update = F.elu(self.conv2(hidden, edge_index, edge_attr))
        hidden = self.norm2(hidden + self.dropout(update))

        slices = {
            name: hidden[offsets[name] : offsets[name] + counts[name]]
            for name in node_types
        }
        robot = self.robot_output(slices["robot"])
        frontier = self.frontier_output(slices["frontier"])
        if "visited" in slices:
            if self.visited_output is None:
                raise RuntimeError("visited output projection was not constructed")
            visited = self.visited_output(slices["visited"])
        else:
            visited = hidden.new_empty((0, self.d_visited))
        if robot.size(0) > 0:
            robot_batch = getattr(graph_data["robot"], "batch", None)
            robot = self.robot_self_attention(robot, batch=robot_batch)
        return robot, frontier, visited

    def _collapse_edges(
        self,
        graph_data: HeteroData,
        *,
        offsets: Mapping[str, int],
        counts: Mapping[str, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        indices = []
        attributes = []
        for edge_type in graph_data.edge_types:
            source, _, target = edge_type
            if source not in offsets or target not in offsets:
                continue
            storage = graph_data[edge_type]
            edge_index = getattr(storage, "edge_index", None)
            if edge_index is None or edge_index.numel() == 0:
                continue
            edge_index = edge_index.to(device=device, dtype=torch.long)
            if bool((edge_index[0] < 0).any()) or bool((edge_index[1] < 0).any()):
                raise ValueError("homogeneous graph edge indices must be non-negative")
            if (
                bool((edge_index[0] >= counts[source]).any())
                or bool((edge_index[1] >= counts[target]).any())
            ):
                raise ValueError(f"edge indices exceed node count for {edge_type}")
            shifted = edge_index.clone()
            shifted[0] += int(offsets[source])
            shifted[1] += int(offsets[target])
            indices.append(shifted)

            edge_attr = getattr(storage, "edge_attr", None)
            if edge_attr is None:
                edge_attr = torch.zeros(
                    (edge_index.size(1), 0), device=device, dtype=dtype
                )
            else:
                edge_attr = edge_attr.to(device=device, dtype=dtype)
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.unsqueeze(-1)
                if edge_attr.dim() != 2 or edge_attr.size(0) != edge_index.size(1):
                    raise ValueError(f"edge_attr must align with {edge_type}")
            if edge_attr.size(1) > self.edge_width:
                raise ValueError(
                    f"edge_attr width {edge_attr.size(1)} exceeds homogeneous_edge_dim "
                    f"{self.edge_width} for {edge_type}"
                )
            padded = edge_attr.new_zeros((edge_attr.size(0), self.edge_width))
            padded[:, : edge_attr.size(1)] = edge_attr
            attributes.append(padded)

        if not indices:
            return (
                torch.empty((2, 0), device=device, dtype=torch.long),
                torch.empty((0, self.edge_width), device=device, dtype=dtype),
            )
        return torch.cat(indices, dim=1), torch.cat(attributes, dim=0)

    @staticmethod
    def _device_dtype(graph_data: HeteroData) -> Tuple[torch.device, torch.dtype]:
        for value in graph_data.x_dict.values():
            if value is not None:
                dtype = value.dtype if value.is_floating_point() else torch.float32
                return value.device, dtype
        return torch.device("cpu"), torch.float32


__all__ = [
    "ABLATION_SCHEMA",
    "CurrentRobotContextEncoder",
    "HomogeneousGraphFloorEncoder",
    "ScorerAblation",
    "apply_scorer_ablation_config",
    "memoryless_aux_pair_feature_view",
    "memoryless_gain_discovery_target_view",
    "memoryless_frontier_anchor_grid",
    "memoryless_graph_view",
    "memoryless_gain_patch_view",
    "memoryless_frontier_anchor_view",
    "memoryless_history_view",
    "resolve_scorer_ablation",
]
