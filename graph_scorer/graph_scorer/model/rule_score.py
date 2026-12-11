"""Rule-based normalized pseudo-score for v2.2 Phase 1 (designv2.2 §4).

Computes a weak rule-score from graph features and path data.
Used as soft supervision target for the score head via KL loss.

rule_score_raw_ij =
  + w_gain  * frontier_potential_j
  + w_valid * valid_mask_ij
  - w_dist  * normalized_topo_path_length_ij
  - w_risk  * current_comm_risk_i
  - w_batt  * low_battery_penalty_i
  - w_comp  * current_compute_delay_i

Per-robot normalization via softmax (τ=3.0).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData


# Default weights for rule-score components
DEFAULT_RULE_WEIGHTS = {
    "w_gain": 1.0,
    "w_valid": 0.5,
    "w_dist": 0.5,
    "w_risk": 0.3,
    "w_batt": 0.3,
    "w_comp": 0.2,
}

# Frontier feature indices (from node_features.py)
FRONTIER_INFO_GAIN_IDX = 2
FRONTIER_STRUCTURE_IDX = 3
FRONTIER_HAZARD_IDX = 4
FRONTIER_OBJECTIVE_IDX = 5
FRONTIER_STABILITY_IDX = 8

# Robot feature indices (from node_features.py)
ROBOT_BATTERY_IDX = 16      # battery (normalized 0-1, 1=full)
ROBOT_COMPUTE_IDX = 17      # compute (normalized 0-1, 1=available)
ROBOT_COMM_QUALITY_IDX = 18 # comm_quality (normalized 0-1)


def compute_frontier_potential(frontier_x: torch.Tensor) -> torch.Tensor:
    """Compute frontier potential from node features.

    potential_j = info_gain_j × (1 - hazard_j) × objective_j × stability_j

    Args:
        frontier_x: [M, 9] frontier node features

    Returns:
        [M] frontier potential scores
    """
    if frontier_x.size(0) == 0:
        return torch.zeros(0, device=frontier_x.device, dtype=frontier_x.dtype)

    info_gain = frontier_x[:, FRONTIER_INFO_GAIN_IDX].clamp(min=0)
    hazard = frontier_x[:, FRONTIER_HAZARD_IDX].clamp(0, 1)
    objective = frontier_x[:, FRONTIER_OBJECTIVE_IDX].clamp(0, 1)
    stability = frontier_x[:, FRONTIER_STABILITY_IDX].clamp(0, 1)

    return info_gain * (1.0 - hazard) * objective * stability


def compute_rule_score(
    graph_data: HeteroData,
    path_data: Optional[Dict[str, torch.Tensor]] = None,
    valid_mask: Optional[torch.Tensor] = None,
    weights: Optional[Dict[str, float]] = None,
    temperature: float = 3.0,
) -> torch.Tensor:
    """Compute rule-based normalized pseudo-score.

    Args:
        graph_data: HeteroData with robot/frontier node features
        path_data: optional dict with 'topo_path_length' [N, M]
        valid_mask: [N, M] bool, True = valid pair
        weights: override default rule weights
        temperature: softmax temperature for normalization

    Returns:
        [N, M] normalized rule-score (softmax per robot)
    """
    w = dict(DEFAULT_RULE_WEIGHTS)
    if weights is not None:
        w.update(weights)

    robot_x = graph_data["robot"].x  # [N, 22]
    frontier_x = graph_data["frontier"].x  # [M, 9]
    device = robot_x.device
    dtype = robot_x.dtype

    num_robots = robot_x.size(0)
    num_frontiers = frontier_x.size(0)

    if num_robots == 0 or num_frontiers == 0:
        return torch.zeros(num_robots, num_frontiers, device=device, dtype=dtype)

    # 1. Frontier potential [M]
    frontier_potential = compute_frontier_potential(frontier_x)

    # 2. Path distance [N, M]
    if path_data is not None and "topo_path_length" in path_data:
        topo_dist = path_data["topo_path_length"].to(device=device, dtype=dtype)
        if topo_dist.shape != (num_robots, num_frontiers):
            topo_dist = torch.zeros(num_robots, num_frontiers, device=device, dtype=dtype)
        # Normalize: cap at max valid distance
        max_dist = topo_dist[topo_dist < float("inf")].max() if (topo_dist < float("inf")).any() else 1.0
        topo_dist_norm = (topo_dist / max_dist.clamp(min=1e-6)).clamp(0, 1)
        # Inf → 1.0 (worst case)
        topo_dist_norm = torch.where(torch.isinf(topo_dist), torch.ones_like(topo_dist_norm), topo_dist_norm)
    else:
        # Fallback: use euclidean distance from edge features
        topo_dist_norm = _euclidean_dist_from_edges(graph_data, num_robots, num_frontiers)

    # 3. Robot resource states [N]
    battery = robot_x[:, ROBOT_BATTERY_IDX].clamp(0, 1)  # 1=full, 0=empty
    low_battery_penalty = (1.0 - battery)  # high when battery is low

    compute_avail = robot_x[:, ROBOT_COMPUTE_IDX].clamp(0, 1)  # 1=available
    compute_delay = 1.0 - compute_avail  # high when compute is busy

    comm_quality = robot_x[:, ROBOT_COMM_QUALITY_IDX].clamp(0, 1)  # 1=good
    comm_risk = 1.0 - comm_quality  # high when comm is bad

    # 4. Build raw rule-score [N, M]
    # Broadcast: [N, 1] ops with [1, M] → [N, M]
    gain_term = w["w_gain"] * frontier_potential.unsqueeze(0)  # [1, M]

    valid_term = torch.zeros(num_robots, num_frontiers, device=device, dtype=dtype)
    if valid_mask is not None:
        valid_term = w["w_valid"] * valid_mask.to(device=device, dtype=dtype)

    dist_term = w["w_dist"] * topo_dist_norm  # [N, M]

    risk_term = w["w_risk"] * comm_risk.unsqueeze(1).expand(-1, num_frontiers)  # [N, M]
    batt_term = w["w_batt"] * low_battery_penalty.unsqueeze(1).expand(-1, num_frontiers)
    comp_term = w["w_comp"] * compute_delay.unsqueeze(1).expand(-1, num_frontiers)

    rule_score_raw = gain_term + valid_term - dist_term - risk_term - batt_term - comp_term

    # 5. Per-robot softmax normalization
    if valid_mask is not None:
        # Mask invalid pairs to -inf before softmax
        rule_score_raw = rule_score_raw.masked_fill(~valid_mask, float("-inf"))
        # Handle all-invalid rows
        all_invalid = ~valid_mask.any(dim=1)
        if all_invalid.any():
            rule_score_raw[all_invalid] = 0.0

    rule_score = F.softmax(rule_score_raw / temperature, dim=-1)

    return rule_score


def _euclidean_dist_from_edges(
    graph_data: HeteroData,
    num_robots: int,
    num_frontiers: int,
) -> torch.Tensor:
    """Fallback: extract euclidean distance from robot→frontier edge features."""
    device = graph_data["robot"].x.device
    dtype = graph_data["robot"].x.dtype
    dist = torch.ones(num_robots, num_frontiers, device=device, dtype=dtype)

    edge_key = ("robot", "to", "frontier")
    if edge_key in graph_data.edge_types:
        edge_index = graph_data[edge_key].edge_index
        edge_attr = graph_data[edge_key].edge_attr
        if edge_index.numel() > 0 and edge_attr.size(-1) > 2:
            # edge_attr dim 2 = distance_norm
            dist[edge_index[0], edge_index[1]] = edge_attr[:, 2].to(device=device, dtype=dtype)

    return dist
