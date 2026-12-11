"""
encoder.py - GraphFloorEncoder

Single-branch GNN encoder for multi-robot exploration graph.
Adapted from ServerViewGNN (rl_explore/graph_feature.py) without the dual-branch critic.

Architecture:
- 3 node types: robot[23], frontier[configurable: 9 legacy / 19 topology], visited[14]
- 9 edge types
- Layer 1: RGCN (HeteroConv + AdapterRGCNConv) for message passing
- Layer 2: GATv2 (HeteroConv + GATv2Conv with edge_dim) for edge-conditioned attention
- RobotSelfAttention: 4-head self-attention over robot embeddings
- Residual connections + ELU activation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, RGCNConv
from torch_geometric.data import HeteroData


class AdapterRGCNConv(RGCNConv):
    """
    Wrapper for RGCNConv to work with HeteroConv.
    Generates dummy edge_type since HeteroConv passes one edge type at a time.
    """
    def forward(self, x, edge_index, edge_attr=None):
        num_edges = edge_index.size(1)
        dummy_edge_type = torch.zeros(num_edges, dtype=torch.long, device=edge_index.device)
        return super().forward(x, edge_index, edge_type=dummy_edge_type)


class RobotSelfAttention(nn.Module):
    """
    Multi-head self-attention over robot embeddings.
    Replaces explicit robot-robot edges for inter-robot communication.
    """

    def __init__(self, d_robot: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_robot = d_robot
        self.num_heads = num_heads
        self.head_dim = d_robot // num_heads

        assert d_robot % num_heads == 0, f"d_robot ({d_robot}) must be divisible by num_heads ({num_heads})"

        self.q_proj = nn.Linear(d_robot, d_robot)
        self.k_proj = nn.Linear(d_robot, d_robot)
        self.v_proj = nn.Linear(d_robot, d_robot)
        self.out_proj = nn.Linear(d_robot, d_robot)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_robot)

    def forward(
        self,
        robot_embeds: torch.Tensor,
        batch: torch.Tensor = None,
        attn_bias: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Apply self-attention over robot embeddings.

        Args:
            robot_embeds: [N, d_robot] where N is number of robots
            batch: Optional [N] tensor indicating which graph each robot belongs to.
            attn_bias: Optional [N, N] additive spatial/confidence attention bias.

        Returns:
            Updated robot embeddings [N, d_robot]
        """
        if robot_embeds.size(0) <= 1:
            return robot_embeds

        N = robot_embeds.size(0)

        Q = self.q_proj(robot_embeds)
        K = self.k_proj(robot_embeds)
        V = self.v_proj(robot_embeds)

        Q = Q.view(N, self.num_heads, self.head_dim)
        K = K.view(N, self.num_heads, self.head_dim)
        V = V.view(N, self.num_heads, self.head_dim)

        scores = torch.einsum('ihd,jhd->hij', Q, K) / (self.head_dim ** 0.5)
        if attn_bias is not None and tuple(attn_bias.shape) == (N, N):
            scores = scores + attn_bias.to(device=scores.device, dtype=scores.dtype).unsqueeze(0)

        if batch is not None:
            same_graph = batch.unsqueeze(0) == batch.unsqueeze(1)
            scores = scores.masked_fill(~same_graph.unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.einsum('hij,jhd->ihd', attn_weights, V)
        context = context.contiguous().view(N, self.d_robot)

        output = self.out_proj(context)
        return self.layer_norm(robot_embeds + output)


class VisitedGraphTransformerLayer(nn.Module):
    """Transformer layer with additive visited-topology attention bias."""

    def __init__(self, d_visited: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_visited % num_heads != 0:
            raise ValueError(f"d_visited ({d_visited}) must be divisible by num_heads ({num_heads})")
        self.d_visited = int(d_visited)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_visited // self.num_heads

        self.q_proj = nn.Linear(self.d_visited, self.d_visited)
        self.k_proj = nn.Linear(self.d_visited, self.d_visited)
        self.v_proj = nn.Linear(self.d_visited, self.d_visited)
        self.out_proj = nn.Linear(self.d_visited, self.d_visited)

        self.norm_attn = nn.LayerNorm(self.d_visited)
        self.norm_ffn = nn.LayerNorm(self.d_visited)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_visited, self.d_visited * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_visited * 2, self.d_visited),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        if x.size(0) <= 1:
            return x

        num_nodes = x.size(0)
        q = self.q_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(num_nodes, self.num_heads, self.head_dim)

        scores = torch.einsum("ihd,jhd->hij", q, k) / (self.head_dim ** 0.5)
        scores = scores + attn_bias.unsqueeze(0)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.einsum("hij,jhd->ihd", attn, v).contiguous().view(num_nodes, self.d_visited)
        x = self.norm_attn(x + self.dropout(self.out_proj(context)))
        x = self.norm_ffn(x + self.dropout(self.ffn(x)))
        return x


class VisitedGraphTransformerEncoder(nn.Module):
    """Topology-aware encoder for the static visited-region subgraph."""

    def __init__(
        self,
        d_visited: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        distance_scale: float = 2.0,
        disconnected_bias: float = -4.0,
    ):
        super().__init__()
        self.distance_scale = float(distance_scale)
        self.disconnected_bias = float(disconnected_bias)
        self.layers = nn.ModuleList(
            [
                VisitedGraphTransformerLayer(
                    d_visited=d_visited,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(max(int(num_layers), 0))
            ]
        )

    def forward(
        self,
        visited_embeds: torch.Tensor,
        edge_index: torch.Tensor = None,
        edge_attr: torch.Tensor = None,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        if visited_embeds.size(0) <= 1 or len(self.layers) == 0:
            return visited_embeds

        attn_bias = self._build_attention_bias(
            num_nodes=visited_embeds.size(0),
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch,
            device=visited_embeds.device,
            dtype=visited_embeds.dtype,
        )
        out = visited_embeds
        for layer in self.layers:
            out = layer(out, attn_bias)
        return out

    def _build_attention_bias(
        self,
        num_nodes: int,
        edge_index: torch.Tensor = None,
        edge_attr: torch.Tensor = None,
        batch: torch.Tensor = None,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if num_nodes <= 1:
            return torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)

        inf = torch.tensor(float("inf"), device=device, dtype=dtype)
        dist = torch.full((num_nodes, num_nodes), inf, device=device, dtype=dtype)
        diag = torch.arange(num_nodes, device=device)
        dist[diag, diag] = 0.0

        if edge_index is not None and edge_index.numel() > 0:
            src = edge_index[0].to(device=device, dtype=torch.long)
            dst = edge_index[1].to(device=device, dtype=torch.long)
            if edge_attr is not None and edge_attr.numel() > 0:
                weights = edge_attr.to(device=device, dtype=dtype).view(-1)
            else:
                weights = torch.ones(src.size(0), device=device, dtype=dtype)
            weights = torch.clamp(weights, min=1e-4)
            dist[src, dst] = torch.minimum(dist[src, dst], weights)

        for via in range(num_nodes):
            dist = torch.minimum(dist, dist[:, via:via + 1] + dist[via:via + 1, :])

        connected = torch.isfinite(dist)
        bias = torch.full((num_nodes, num_nodes), self.disconnected_bias, device=device, dtype=dtype)
        bias[connected] = -self.distance_scale * dist[connected]
        bias[diag, diag] = 0.0

        if batch is not None:
            batch = batch.to(device=device)
            same_graph = batch.unsqueeze(0) == batch.unsqueeze(1)
            bias = bias.masked_fill(~same_graph, self.disconnected_bias)
            bias[diag, diag] = 0.0
        return bias


class GraphFloorEncoder(nn.Module):
    """
    Single-branch GNN encoder for collaborative frontier assignment.

    Node types: robot[23], frontier[configurable], visited[14]
    Output dims: robot[128], frontier[64], visited[32]
    """

    def __init__(self, config=None, dropout: float = 0.1, num_heads: int = 4):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}

        # Dimensions
        self.d_robot = 128
        self.d_frontier = 64
        self.d_visited = 32
        self.d_message = 64

        # Raw input dims
        self.raw_robot = 23
        _raw_frontier_cfg = model_cfg.get("raw_frontier", model_cfg.get("frontier_feature_dim"))
        if _raw_frontier_cfg is None:
            # Legacy fallback: the current graph builder emits 19-dim frontier
            # features; configs must set model.raw_frontier explicitly. Keeping
            # the old default (9) for bit-compat with config-less callers, but
            # loudly, so a 19-dim shape mismatch is traceable to this line.
            import warnings

            warnings.warn(
                "raw_frontier not set in model config; falling back to legacy 9 dims "
                "(current ScorerGraphBuilder emits 19). Set model.raw_frontier explicitly.",
                stacklevel=2,
            )
            _raw_frontier_cfg = 9
        self.raw_frontier = int(_raw_frontier_cfg)
        self.frontier_extra_adapter_enabled = bool(
            model_cfg.get("frontier_extra_adapter_enabled", False)
        )
        self.frontier_base_feature_dim = int(
            model_cfg.get("frontier_base_feature_dim", self.raw_frontier)
        )
        if not 0 < self.frontier_base_feature_dim <= self.raw_frontier:
            raise ValueError(
                "model.frontier_base_feature_dim must be in [1, raw_frontier]"
            )
        if self.frontier_extra_adapter_enabled and (
            self.frontier_base_feature_dim >= self.raw_frontier
        ):
            raise ValueError(
                "frontier_extra_adapter_enabled requires at least one extra frontier feature"
            )
        if not self.frontier_extra_adapter_enabled and (
            self.frontier_base_feature_dim != self.raw_frontier
        ):
            raise ValueError(
                "frontier_base_feature_dim may differ from raw_frontier only when "
                "frontier_extra_adapter_enabled=true"
            )
        self.raw_visited = 14
        self.use_visited_nodes = bool(
            model_cfg.get("graph_use_visited_nodes", True)
        )
        # Coupled encoder upgrade (opt-in, default False for bit-identical legacy checkpoint compat):
        #   - Pre-Norm on raw node inputs
        #   - L1 upgraded from edge-blind RGCN to edge-aware GATv2Conv + Pre-Norm L1->L2 residual
        #   - Distance & pose-confidence biased RobotSelfAttention interleaved BETWEEN L1 and L2
        #     so coordinated robot intent propagates back into Frontier nodes during L2.
        self.coupled_encoder_enabled = bool(
            model_cfg.get("coupled_encoder_enabled", False)
        )
        if self.coupled_encoder_enabled:
            self.robot_in_norm = nn.LayerNorm(self.raw_robot)
            self.frontier_in_norm = nn.LayerNorm(self.frontier_base_feature_dim)
            self.visited_in_norm = nn.LayerNorm(self.raw_visited) if self.use_visited_nodes else None
        else:
            self.robot_in_norm = None
            self.frontier_in_norm = None
            self.visited_in_norm = None

        # ========== Node Encoders ==========
        self.robot_encoder = nn.Sequential(
            nn.Linear(self.raw_robot, 64),
            nn.ReLU(),
            nn.Linear(64, self.d_robot),
        )

        self.frontier_encoder = nn.Sequential(
            nn.Linear(self.frontier_base_feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, self.d_frontier),
        )
        self.frontier_extra_adapter = None
        if self.frontier_extra_adapter_enabled:
            self.frontier_extra_adapter = nn.Linear(
                self.raw_frontier - self.frontier_base_feature_dim,
                self.d_frontier,
                bias=False,
            )
            # A warm-started expanded model must be functionally identical to
            # the 19-D checkpoint until the new causal feature is trained.
            nn.init.zeros_(self.frontier_extra_adapter.weight)

        self.visited_encoder = None
        self.visited_topology_encoder = None
        if self.use_visited_nodes:
            self.visited_encoder = nn.Sequential(
                nn.Linear(self.raw_visited, 16),
                nn.ReLU(),
                nn.Linear(16, self.d_visited),
            )

            self.visited_topology_encoder = VisitedGraphTransformerEncoder(
                d_visited=self.d_visited,
                num_heads=num_heads,
                num_layers=1,
                dropout=dropout,
            )

        # ========== Message Projections (to unified d_message=64) ==========
        self.proj_robot = nn.Linear(self.d_robot, self.d_message)
        self.proj_frontier = nn.Linear(self.d_frontier, self.d_message)
        self.proj_visited = (
            nn.Linear(self.d_visited, self.d_message)
            if self.use_visited_nodes
            else None
        )

        # ========== Metadata ==========
        all_edge_types = [
            ('robot', 'collaborate', 'robot'),
            ('robot', 'to', 'frontier'),
            ('frontier', 'from', 'robot'),
            ('frontier', 'near', 'frontier'),
            ('robot', 'near', 'visited'),
            ('visited', 'from', 'robot'),
            ('visited', 'connect', 'visited'),
            ('frontier', 'near', 'visited'),
            ('visited', 'from', 'frontier'),
        ]
        active_node_types = (
            ['robot', 'frontier', 'visited']
            if self.use_visited_nodes
            else ['robot', 'frontier']
        )
        active_edge_types = (
            all_edge_types
            if self.use_visited_nodes
            else [
                edge_type
                for edge_type in all_edge_types
                if 'visited' not in (edge_type[0], edge_type[2])
            ]
        )
        self.metadata = (
            active_node_types,
            active_edge_types,
        )

        # ========== Edge Dimensions & GNN Layer 1 / Layer 2 ==========
        self.edge_dims = {
            ('robot', 'collaborate', 'robot'): 12,
            ('robot', 'to', 'frontier'): 7,
            ('frontier', 'from', 'robot'): 7,
            ('frontier', 'near', 'frontier'): 3,
            ('robot', 'near', 'visited'): 1,
            ('visited', 'from', 'robot'): 1,
            ('visited', 'connect', 'visited'): 1,
            ('frontier', 'near', 'visited'): 1,
            ('visited', 'from', 'frontier'): 1,
        }

        if self.coupled_encoder_enabled:
            # L1 edge-aware GATv2Conv (uses full distance/bearing/comm edge_attr from layer 1)
            self.conv1 = HeteroConv({
                edge_type: GATv2Conv(
                    in_channels=(-1, -1),
                    out_channels=self.d_message // num_heads,
                    heads=num_heads,
                    edge_dim=self.edge_dims.get(edge_type),
                    add_self_loops=False,
                    dropout=dropout,
                )
                for edge_type in self.metadata[1]
            }, aggr='sum')
            self.l1_norms = nn.ModuleDict({
                nt: nn.LayerNorm(self.d_message) for nt in self.metadata[0]
            })
            self.l2_norms = nn.ModuleDict({
                nt: nn.LayerNorm(self.d_message) for nt in self.metadata[0]
            })
            self.mid_robot_self_attention = RobotSelfAttention(
                d_robot=self.d_message,
                num_heads=num_heads,
                dropout=dropout,
            )
            self.robot_attn_dist_scale = nn.Parameter(torch.tensor(0.0))
            self.robot_attn_conf_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.conv1 = HeteroConv({
                edge_type: AdapterRGCNConv(
                    in_channels=self.d_message,
                    out_channels=self.d_message,
                    num_relations=1,
                )
                for edge_type in self.metadata[1]
            }, aggr='sum')
            self.l1_norms = None
            self.l2_norms = None
            self.mid_robot_self_attention = None
            self.robot_attn_dist_scale = None
            self.robot_attn_conf_scale = None

        self.conv2 = HeteroConv({
            edge_type: GATv2Conv(
                in_channels=(-1, -1),
                out_channels=self.d_message // num_heads,
                heads=num_heads,
                edge_dim=self.edge_dims.get(edge_type),
                add_self_loops=False,
                dropout=dropout,
            )
            for edge_type in self.metadata[1]
        }, aggr='sum')

        # ========== Output Projections (message -> target dim) + Residual ==========
        self.proj_message_to_robot = nn.Linear(self.d_message, self.d_robot)
        self.proj_message_to_frontier = nn.Linear(self.d_message, self.d_frontier)
        self.proj_message_to_visited = (
            nn.Linear(self.d_message, self.d_visited)
            if self.use_visited_nodes
            else None
        )

        # ========== Robot Self-Attention ==========
        self.robot_self_attention = RobotSelfAttention(
            d_robot=self.d_robot,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_data: HeteroData):
        """
        Forward pass.

        Args:
            graph_data: HeteroData with node features and edge indices/attributes.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                (robot_embeds [N_r, 128], frontier_embeds [N_f, 64], visited_embeds [N_v, 32])
        """
        device = self._get_device(graph_data)

        # ========== 1. Encode Node Features ==========
        x_dict = {}

        if 'robot' in graph_data.x_dict and graph_data['robot'].num_nodes > 0:
            rx = graph_data['robot'].x
            x_dict['robot'] = self.robot_encoder(self.robot_in_norm(rx) if self.robot_in_norm is not None else rx)
        else:
            x_dict['robot'] = torch.empty((0, self.d_robot), device=device)

        if 'frontier' in graph_data.x_dict and graph_data['frontier'].num_nodes > 0:
            frontier_x = graph_data['frontier'].x
            if frontier_x.dim() != 2 or frontier_x.size(1) != self.raw_frontier:
                raise ValueError(
                    "frontier feature width does not match model.raw_frontier: "
                    f"{tuple(frontier_x.shape)} vs {self.raw_frontier}"
                )
            fx_base = frontier_x[:, : self.frontier_base_feature_dim]
            x_dict['frontier'] = self.frontier_encoder(
                self.frontier_in_norm(fx_base) if self.frontier_in_norm is not None else fx_base
            )
            if self.frontier_extra_adapter is not None:
                x_dict['frontier'] = x_dict['frontier'] + self.frontier_extra_adapter(
                    frontier_x[:, self.frontier_base_feature_dim :]
                )
        else:
            x_dict['frontier'] = torch.empty((0, self.d_frontier), device=device)

        if (
            self.use_visited_nodes
            and 'visited' in graph_data.x_dict
            and graph_data['visited'].num_nodes > 0
        ):
            if self.visited_encoder is None or self.visited_topology_encoder is None:
                raise RuntimeError("visited encoders were not constructed")
            vx = graph_data['visited'].x
            x_dict['visited'] = self.visited_encoder(
                self.visited_in_norm(vx) if self.visited_in_norm is not None else vx
            )
            vv_edge = ('visited', 'connect', 'visited')
            vv_edge_index = graph_data[vv_edge].edge_index if vv_edge in graph_data.edge_types else None
            vv_edge_attr = graph_data[vv_edge].edge_attr if vv_edge in graph_data.edge_types else None
            visited_batch = getattr(graph_data['visited'], 'batch', None)
            x_dict['visited'] = self.visited_topology_encoder(
                x_dict['visited'],
                edge_index=vv_edge_index,
                edge_attr=vv_edge_attr,
                batch=visited_batch,
            )
        else:
            x_dict['visited'] = torch.empty((0, self.d_visited), device=device)

        # Store initial embeddings for residual
        initial_robot = x_dict['robot'].clone() if x_dict['robot'].size(0) > 0 else x_dict['robot']
        initial_frontier = x_dict['frontier'].clone() if x_dict['frontier'].size(0) > 0 else x_dict['frontier']
        initial_visited = x_dict['visited'].clone() if x_dict['visited'].size(0) > 0 else x_dict['visited']

        # ========== 2. Project to Message Dimension ==========
        h_dict = {}
        h_dict['robot'] = self.proj_robot(x_dict['robot']) if x_dict['robot'].size(0) > 0 else torch.empty((0, self.d_message), device=device)
        h_dict['frontier'] = self.proj_frontier(x_dict['frontier']) if x_dict['frontier'].size(0) > 0 else torch.empty((0, self.d_message), device=device)
        h_dict['visited'] = (
            self.proj_visited(x_dict['visited'])
            if self.proj_visited is not None and x_dict['visited'].size(0) > 0
            else torch.empty((0, self.d_message), device=device)
        )

        # ========== 3. GNN Layer 1: RGCN ==========
        if self.use_visited_nodes:
            edge_index_dict = graph_data.edge_index_dict
            edge_attr_dict = graph_data.edge_attr_dict
        else:
            active_edges = set(self.metadata[1])
            edge_index_dict = {
                edge_type: value
                for edge_type, value in graph_data.edge_index_dict.items()
                if edge_type in active_edges
            }
            edge_attr_dict = {
                edge_type: value
                for edge_type, value in graph_data.edge_attr_dict.items()
                if edge_type in active_edges
            }
            h_dict = {
                node_type: value
                for node_type, value in h_dict.items()
                if node_type in self.metadata[0]
            }
        # Build optional causal robot-robot spatial distance + pose confidence attention bias
        robot_attn_bias = None
        robot_batch = getattr(graph_data['robot'], 'batch', None) if 'robot' in graph_data.x_dict else None
        if (
            self.coupled_encoder_enabled
            and 'robot' in graph_data.x_dict
            and graph_data['robot'].num_nodes > 1
        ):
            rx_raw = graph_data['robot'].x
            r_xy = rx_raw[:, :2]
            r_dist = torch.cdist(r_xy, r_xy)
            bias_dist = -F.softplus(self.robot_attn_dist_scale) * r_dist
            if rx_raw.size(1) > 20:
                # Slot 20 holds pose confidence c_j in (0, 1] (identically 1.0 under ideal channel -> bias 0)
                c_j = rx_raw[:, 20].clamp(0.0, 1.0)
                bias_conf = self.robot_attn_conf_scale * (c_j - 1.0).unsqueeze(0)
                robot_attn_bias = bias_dist + bias_conf
            else:
                robot_attn_bias = bias_dist

        if self.coupled_encoder_enabled:
            # ========== 3. GNN Layer 1: Edge-Aware GATv2 + Pre-Norm Residual ==========
            h_in_l1 = {
                k: (self.l1_norms[k](v) if v.size(0) > 0 and k in self.l1_norms else v)
                for k, v in h_dict.items()
            }
            h_l1 = self.conv1(h_in_l1, edge_index_dict, edge_attr_dict)
            h_dict = {
                k: (
                    h_dict[k] + self.dropout(F.gelu(h_l1[k]))
                    if k in h_l1 and h_l1[k].size(0) == h_dict[k].size(0)
                    else h_dict[k]
                )
                for k in h_dict
            }
            # Interleaved Robot Self-Attention BEFORE L2 -> broadcasts teammate intent into Frontiers in L2!
            if 'robot' in h_dict and h_dict['robot'].size(0) > 1 and self.mid_robot_self_attention is not None:
                h_dict['robot'] = self.mid_robot_self_attention(
                    h_dict['robot'], batch=robot_batch, attn_bias=robot_attn_bias
                )

            # ========== 4. GNN Layer 2: Edge-Aware GATv2 + Pre-Norm Residual ==========
            h_in_l2 = {
                k: (self.l2_norms[k](v) if v.size(0) > 0 and k in self.l2_norms else v)
                for k, v in h_dict.items()
            }
            h_l2 = self.conv2(h_in_l2, edge_index_dict, edge_attr_dict)
            h_out = {
                k: (
                    h_dict[k] + F.gelu(h_l2[k])
                    if k in h_l2 and h_l2[k].size(0) == h_dict[k].size(0)
                    else h_dict[k]
                )
                for k in h_dict
            }
        else:
            h_dict = self.conv1(h_dict, edge_index_dict)
            h_dict = {k: F.elu(v) for k, v in h_dict.items()}
            h_dict = {k: self.dropout(v) for k, v in h_dict.items()}

            # ========== 4. GNN Layer 2: GATv2 ==========
            h_out = self.conv2(h_dict, edge_index_dict, edge_attr_dict)
            h_out = {k: F.elu(v) for k, v in h_out.items()}

        # ========== 5. Output Projections + Residual ==========
        robot_out = self.proj_message_to_robot(
            h_out.get('robot', torch.empty((0, self.d_message), device=device))
        )
        frontier_out = self.proj_message_to_frontier(
            h_out.get('frontier', torch.empty((0, self.d_message), device=device))
        )
        visited_out = (
            self.proj_message_to_visited(
                h_out.get('visited', torch.empty((0, self.d_message), device=device))
            )
            if self.proj_message_to_visited is not None
            else torch.empty((0, self.d_visited), device=device)
        )

        if robot_out.size(0) > 0 and initial_robot.size(0) > 0:
            robot_out = robot_out + initial_robot
        if frontier_out.size(0) > 0 and initial_frontier.size(0) > 0:
            frontier_out = frontier_out + initial_frontier
        if visited_out.size(0) > 0 and initial_visited.size(0) > 0:
            visited_out = visited_out + initial_visited

        # ========== 6. Robot Self-Attention ==========
        if robot_out.size(0) > 0:
            robot_out = self.robot_self_attention(robot_out, batch=robot_batch, attn_bias=robot_attn_bias)

        return robot_out, frontier_out, visited_out

    def _get_device(self, graph_data: HeteroData) -> torch.device:
        """Get device from graph data."""
        if 'robot' in graph_data.x_dict and graph_data['robot'].x is not None:
            return graph_data['robot'].x.device
        return torch.device('cpu')
