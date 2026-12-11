"""Causal, metre-defined semantic affordance roles for frontier decisions.

This module is intentionally independent of branch after-state maps and
privileged semantic labels.  Geometry fixes three mutually exclusive binary
roles first.  Semantic class content and a same-width geometry-support
control are then pooled over exactly the same role and decision-time RGB
support.  The paired 30-vs-30 contract prevents visibility, mask area, or
feature-capacity differences from being misreported as semantic headroom.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from graph_scorer.consequence_features import GAIN_PATH_PATCH_CHANNELS
from graph_scorer.model.role_local_semantic_calibrator import (
    SEMANTIC_CLASS_COUNT,
)


SCHEMA = "semantic_affordance_token.v2"
ROLE_NAMES: Tuple[str, str, str] = (
    "frontier_boundary_proxy",
    "immediate_beyond",
    "room_context",
)
ONTOLOGY_NAMES = (
    "wall_structure",
    "floor_ground",
    "ceiling",
    "door_opening",
    "window_glass_mirror",
    "stairs_railing",
    "seating",
    "table_counter",
    "storage_shelf",
    "bed_bedding",
    "kitchen_appliance",
    "bathroom_fixture",
    "soft_furnishing",
    "plant_nature",
    "person_animal",
    "other_object",
)
USEFUL_CLASS_INDICES = tuple(range(3, 13))
USEFUL_CLASS_NAMES = tuple(ONTOLOGY_NAMES[index] for index in USEFUL_CLASS_INDICES)
SEMANTIC_FEATURE_WIDTH = len(ROLE_NAMES) * len(USEFUL_CLASS_INDICES)
SUPPORT_FEATURE_WIDTH = len(ROLE_NAMES) * len(GAIN_PATH_PATCH_CHANNELS)

# Frozen v22 physical radii.  Every dilation below uses a cell-centre
# Euclidean disk; none uses a square/L-infinity pooling kernel.
CURRENT_SIDE_SEED_RADIUS_M = 0.5
CURRENT_SIDE_OCCUPIED_SHELL_RADIUS_M = 0.5
BOUNDARY_ADJACENCY_RADIUS_M = 0.5
BOUNDARY_FRONTIER_RADIUS_M = 1.5
BOUNDARY_PROXY_EXPANSION_RADIUS_M = 0.5
IMMEDIATE_FRONTIER_RADIUS_M = 2.0
ROOM_FRONTIER_RADIUS_M = 4.0
PATH_EXCLUSION_RADIUS_M = 0.5


def affordance_role_contract() -> Dict[str, Any]:
    """Return the JSON-safe frozen v22 role/feature definition."""

    return {
        "schema": SCHEMA,
        "role_names": list(ROLE_NAMES),
        "input_binarization": "strictly_positive",
        "distance_metric": "euclidean_cell_center_disk",
        "current_side_connectivity": 8,
        "current_side_seed": (
            "known_free_intersection_dilate_0p5m_truncated_path"
        ),
        "known_occupied_shell": (
            "known_occupied_intersection_dilate_0p5m_current_side"
        ),
        "radii_m": {
            "current_side_seed": CURRENT_SIDE_SEED_RADIUS_M,
            "current_side_occupied_shell": (
                CURRENT_SIDE_OCCUPIED_SHELL_RADIUS_M
            ),
            "boundary_adjacency": BOUNDARY_ADJACENCY_RADIUS_M,
            "boundary_frontier": BOUNDARY_FRONTIER_RADIUS_M,
            "boundary_proxy_expansion": BOUNDARY_PROXY_EXPANSION_RADIUS_M,
            "immediate_frontier": IMMEDIATE_FRONTIER_RADIUS_M,
            "room_frontier": ROOM_FRONTIER_RADIUS_M,
            "path_exclusion": PATH_EXCLUSION_RADIUS_M,
        },
        "channels": {
            "known_free": "known_free_fraction",
            "known_occupied": "known_occupied_fraction",
            "target_unknown_pocket": "target_unknown_pocket_fraction",
            "truncated_path": "truncated_belief_astar_path",
            "frontier_target": "frontier_target",
        },
        "frontier_boundary_proxy_definition": (
            "dilate_0p5m(P_adjacent_C_or_Cplus_adjacent_P)_intersection_"
            "dilate_1p5m(F)_intersection_(P_union_Cplus)"
        ),
        "immediate_beyond_definition": (
            "P_intersection_dilate_2m(F)_minus_boundary_proxy_"
            "minus_dilate_0p5m(path)"
        ),
        "room_context_definition": (
            "Cplus_intersection_dilate_4m(F)_minus_boundary_proxy_"
            "minus_immediate_beyond_minus_dilate_0p5m(path)"
        ),
        "roles_binary": True,
        "roles_mutually_exclusive": True,
        "boundary_is_topology_choke": False,
        "semantic_class_indices": list(USEFUL_CLASS_INDICES),
        "semantic_feature_shape": [len(ROLE_NAMES), len(USEFUL_CLASS_INDICES)],
        "support_channel_names": list(GAIN_PATH_PATCH_CHANNELS),
        "support_feature_shape": [
            len(ROLE_NAMES),
            len(GAIN_PATH_PATCH_CHANNELS),
        ],
        "pool_visibility": "decision_time_A_rgb_positive",
        "pool_denominator": "role_cell_count_before_visibility",
        "semantic_confidence_used": False,
        "equal_feature_width": (
            SEMANTIC_FEATURE_WIDTH == SUPPORT_FEATURE_WIDTH == 30
        ),
    }


def _unit_gain_patch(value: Any) -> torch.Tensor:
    patch = torch.as_tensor(value).detach()
    if patch.dim() != 5 or int(patch.shape[2]) != len(
        GAIN_PATH_PATCH_CHANNELS
    ):
        raise ValueError("gain_path_patch must have shape [N,M,10,H,W]")
    if patch.dtype == torch.uint8:
        patch = patch.to(torch.float32) / 255.0
    elif patch.is_floating_point():
        patch = patch.to(torch.float32)
    else:
        raise TypeError("gain_path_patch must be uint8 or floating point")
    if not bool(torch.isfinite(patch).all()) or bool(
        ((patch < 0.0) | (patch > 1.0)).any()
    ):
        raise ValueError("gain_path_patch values must be finite in [0,1]")
    return patch


def _pixel_radius(radius_m: float, resolution_m: float) -> int:
    radius = float(radius_m)
    resolution = float(resolution_m)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("role radius must be finite and non-negative")
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("patch resolution must be finite and positive")
    return int(math.ceil(radius / resolution - 1.0e-12))


def _euclidean_dilate(
    value: torch.Tensor,
    radius_m: float,
    resolution_m: float,
) -> torch.Tensor:
    """Dilate a boolean tensor with a true cell-centre Euclidean disk."""

    if value.dtype != torch.bool or value.dim() != 5 or int(value.shape[2]) != 1:
        raise ValueError("Euclidean dilation expects bool [N,M,1,H,W]")
    pixel_radius = _pixel_radius(radius_m, resolution_m)
    if pixel_radius == 0:
        return value.clone()
    offsets = torch.arange(
        -pixel_radius,
        pixel_radius + 1,
        device=value.device,
        dtype=torch.float64,
    )
    yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
    tolerance = max(1.0e-12, float(radius_m) * 1.0e-9)
    disk = (
        torch.sqrt(xx.square() + yy.square()) * float(resolution_m)
        <= float(radius_m) + tolerance
    ).to(dtype=torch.float32)
    shape = value.shape
    expanded = F.conv2d(
        value.reshape(-1, 1, shape[-2], shape[-1]).to(torch.float32),
        disk.reshape(1, 1, *disk.shape),
        padding=pixel_radius,
    )
    return (expanded > 0.0).reshape(shape)


def _seeded_eight_connected_component(
    support: torch.Tensor,
    seeds: torch.Tensor,
) -> torch.Tensor:
    """Flood all 8-connected support components touched by a seed."""

    if (
        support.dtype != torch.bool
        or seeds.dtype != torch.bool
        or tuple(support.shape) != tuple(seeds.shape)
        or support.dim() != 5
        or int(support.shape[2]) != 1
    ):
        raise ValueError("component flood expects aligned bool [N,M,1,H,W]")
    component = support & seeds
    if not bool(component.any()):
        return component
    shape = component.shape
    maximum_iterations = int(shape[-2]) * int(shape[-1])
    for _ in range(maximum_iterations):
        expanded = F.max_pool2d(
            component.reshape(-1, 1, shape[-2], shape[-1]).to(torch.float32),
            kernel_size=3,
            stride=1,
            padding=1,
        ).reshape(shape) > 0.0
        expanded &= support
        if torch.equal(expanded, component):
            return component
        component = expanded
    raise RuntimeError("8-connected current-side flood did not converge")


def build_affordance_role_masks(
    gain_path_patch: Any,
    *,
    patch_resolution_m: float,
) -> torch.Tensor:
    """Return causal binary ``[N,M,3,H,W]`` v22 role masks."""

    patch = _unit_gain_patch(gain_path_patch)
    channel = {name: index for index, name in enumerate(GAIN_PATH_PATCH_CHANNELS)}

    def binary(name: str) -> torch.Tensor:
        return (patch[:, :, channel[name]] > 0.0).unsqueeze(2)

    known_free = binary("known_free_fraction")
    known_occupied = binary("known_occupied_fraction")
    pocket = binary("target_unknown_pocket_fraction")
    path = binary("truncated_belief_astar_path")
    frontier = binary("frontier_target")

    seeds = known_free & _euclidean_dilate(
        path, CURRENT_SIDE_SEED_RADIUS_M, patch_resolution_m
    )
    current_side = _seeded_eight_connected_component(known_free, seeds)
    current_side_plus = current_side | (
        known_occupied
        & _euclidean_dilate(
            current_side,
            CURRENT_SIDE_OCCUPIED_SHELL_RADIUS_M,
            patch_resolution_m,
        )
    )

    near_frontier_boundary = _euclidean_dilate(
        frontier, BOUNDARY_FRONTIER_RADIUS_M, patch_resolution_m
    )
    adjacent_boundary = (
        pocket
        & _euclidean_dilate(
            current_side, BOUNDARY_ADJACENCY_RADIUS_M, patch_resolution_m
        )
    ) | (
        current_side_plus
        & _euclidean_dilate(
            pocket, BOUNDARY_ADJACENCY_RADIUS_M, patch_resolution_m
        )
    )
    boundary_seed = adjacent_boundary & near_frontier_boundary
    boundary_proxy = (
        _euclidean_dilate(
            boundary_seed,
            BOUNDARY_PROXY_EXPANSION_RADIUS_M,
            patch_resolution_m,
        )
        & near_frontier_boundary
        & (pocket | current_side_plus)
    )

    path_exclusion = _euclidean_dilate(
        path, PATH_EXCLUSION_RADIUS_M, patch_resolution_m
    )
    immediate_beyond = (
        pocket
        & _euclidean_dilate(
            frontier, IMMEDIATE_FRONTIER_RADIUS_M, patch_resolution_m
        )
        & ~boundary_proxy
        & ~path_exclusion
    )
    room_context = (
        current_side_plus
        & _euclidean_dilate(
            frontier, ROOM_FRONTIER_RADIUS_M, patch_resolution_m
        )
        & ~boundary_proxy
        & ~immediate_beyond
        & ~path_exclusion
    )

    roles_bool = torch.cat(
        (boundary_proxy, immediate_beyond, room_context), dim=2
    )
    if bool((roles_bool.to(torch.int8).sum(dim=2) > 1).any()):
        raise RuntimeError("semantic affordance roles are not mutually exclusive")
    roles = roles_bool.to(torch.float32)
    if tuple(roles.shape[:2]) != tuple(patch.shape[:2]) or tuple(
        roles.shape[2:]
    ) != (len(ROLE_NAMES), int(patch.shape[-2]), int(patch.shape[-1])):
        raise RuntimeError("semantic affordance role layout drifted")
    return roles


def _valid_mask(value: Any, *, pair_shape: Tuple[int, int]) -> torch.Tensor:
    raw = torch.as_tensor(value)
    if tuple(raw.shape) == pair_shape + (1,):
        return raw.squeeze(-1).bool()
    if tuple(raw.shape) == pair_shape:
        return raw.bool()
    raise ValueError("patch_valid_mask must have shape [N,M] or [N,M,1]")


def _rgb_visibility(value: Any, *, reference: torch.Tensor) -> torch.Tensor:
    visible = torch.as_tensor(value, device=reference.device).to(torch.float32)
    expected = (
        int(reference.shape[0]),
        int(reference.shape[1]),
        1,
        int(reference.shape[-2]),
        int(reference.shape[-1]),
    )
    if tuple(visible.shape) != expected:
        raise ValueError("rgb_availability must have shape [N,M,1,H,W]")
    if not bool(torch.isfinite(visible).all()) or bool(
        ((visible < 0.0) | (visible > 1.0)).any()
    ):
        raise ValueError("rgb_availability must be finite in [0,1]")
    return visible > 0.0


def _pool_features(
    content: torch.Tensor,
    *,
    visible: torch.Tensor,
    roles: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if content.dim() != 5 or tuple(content.shape[:2]) != tuple(roles.shape[:2]):
        raise ValueError("role content does not align with role masks")
    if tuple(content.shape[-2:]) != tuple(roles.shape[-2:]):
        raise ValueError("role content spatial shape drifted")
    evidence = content * visible.to(dtype=content.dtype)
    denominator = roles.sum(dim=(-2, -1))
    numerator = torch.einsum(
        "nmchw,nmrhw->nmrc",
        evidence,
        roles.to(device=content.device, dtype=content.dtype),
    )
    features = numerator / denominator.unsqueeze(-1).clamp_min(1.0e-12)
    features = torch.where(
        denominator.unsqueeze(-1) > 0.0,
        features,
        torch.zeros_like(features),
    )
    return torch.where(
        valid[:, :, None, None], features, torch.zeros_like(features)
    )


def extract_semantic_and_support_affordance_features(
    semantic_patch: Any,
    rgb_availability: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
    *,
    patch_resolution_m: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return semantic30, support30, validity, and shared role masks."""

    semantic = torch.as_tensor(semantic_patch)
    if semantic.dim() != 5 or int(semantic.shape[2]) != SEMANTIC_CLASS_COUNT + 1:
        raise ValueError("semantic_patch must have shape [N,M,17,H,W]")
    probability = semantic[:, :, :SEMANTIC_CLASS_COUNT].to(torch.float32)
    if not bool(torch.isfinite(probability).all()) or bool(
        ((probability < 0.0) | (probability > 1.0)).any()
    ):
        raise ValueError("semantic probability must be finite in [0,1]")
    gain = _unit_gain_patch(gain_path_patch).to(device=probability.device)
    if tuple(gain.shape[:2]) != tuple(probability.shape[:2]) or tuple(
        gain.shape[-2:]
    ) != tuple(probability.shape[-2:]):
        raise ValueError("gain_path_patch does not align with semantic_patch")
    valid = _valid_mask(
        patch_valid_mask,
        pair_shape=(int(probability.shape[0]), int(probability.shape[1])),
    ).to(device=probability.device)
    visible = _rgb_visibility(rgb_availability, reference=probability)
    roles = build_affordance_role_masks(
        gain,
        patch_resolution_m=float(patch_resolution_m),
    ).to(device=probability.device)

    semantic_features = _pool_features(
        probability[:, :, list(USEFUL_CLASS_INDICES)],
        visible=visible,
        roles=roles,
        valid=valid,
    )
    support_features = _pool_features(
        gain,
        visible=visible,
        roles=roles,
        valid=valid,
    )
    roles = torch.where(
        valid[:, :, None, None, None], roles, torch.zeros_like(roles)
    )
    expected = (len(ROLE_NAMES), len(USEFUL_CLASS_INDICES))
    if tuple(semantic_features.shape[-2:]) != expected:
        raise RuntimeError("semantic affordance feature is not 3x10")
    if tuple(support_features.shape[-2:]) != (
        len(ROLE_NAMES),
        len(GAIN_PATH_PATCH_CHANNELS),
    ):
        raise RuntimeError("support-control feature is not 3x10")
    return semantic_features, support_features, valid, roles


def extract_semantic_affordance_features(
    semantic_patch: Any,
    rgb_availability: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
    *,
    patch_resolution_m: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool useful class probabilities into the three frozen roles."""

    semantic, _, valid, roles = extract_semantic_and_support_affordance_features(
        semantic_patch,
        rgb_availability,
        gain_path_patch,
        patch_valid_mask,
        patch_resolution_m=patch_resolution_m,
    )
    return semantic, valid, roles


def extract_affordance_support_features(
    semantic_patch: Any,
    rgb_availability: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
    *,
    patch_resolution_m: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the same-mask, same-width, semantic-blind support control."""

    _, support, valid, roles = extract_semantic_and_support_affordance_features(
        semantic_patch,
        rgb_availability,
        gain_path_patch,
        patch_valid_mask,
        patch_resolution_m=patch_resolution_m,
    )
    return support, valid, roles


__all__ = [
    "ONTOLOGY_NAMES",
    "ROLE_NAMES",
    "SCHEMA",
    "SEMANTIC_FEATURE_WIDTH",
    "SUPPORT_FEATURE_WIDTH",
    "USEFUL_CLASS_INDICES",
    "USEFUL_CLASS_NAMES",
    "affordance_role_contract",
    "build_affordance_role_masks",
    "extract_affordance_support_features",
    "extract_semantic_affordance_features",
    "extract_semantic_and_support_affordance_features",
]
