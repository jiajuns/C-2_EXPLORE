"""Decision-time public KEEP identity contract for Physical Switching.

The Physical Switch head used to recover the currently locked frontier by
matching floating point coordinates in several different call sites.  That is
not a safe identity mechanism: a rounded coordinate can fall on either side
of the tolerance boundary and private KEEP has no public frontier column at
all.  This module is deliberately a small leaf module.  It only consumes the
decision-time public frontier list, the deployment action mask, and the
current locked target; it never imports model, teacher, or decoder code.

``nearest_then_action_v2`` is the versioned rule used by new deployments:
first choose the nearest *public* column (ties go to the lowest column), then
check the distance tolerance and the action mask.  An invalid nearest column
is not replaced by the second-nearest valid column.  A locked target without a
public match is represented as private KEEP (``public_keep_index == -1`` and
an all-false same mask).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch


LEGACY_KEEP_MATCH_CONTRACT = "legacy_all_within_tolerance_v1"
EXPLICIT_KEEP_MATCH_CONTRACT = "nearest_then_action_v2"
LEGACY_PUBLIC_KEEP_INPUT_CONTRACT = "legacy_geometry_recompute_v0"
EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT = "decision_layer_explicit_v1"
PUBLIC_KEEP_SCHEMA = "public_keep_identity.v1"


def _as_tensor(value: Any, *, dtype: torch.dtype, name: str) -> torch.Tensor:
    try:
        raw = torch.as_tensor(value).detach().cpu()
        if dtype == torch.bool and raw.dtype != torch.bool:
            if raw.numel() and not bool(((raw == 0) | (raw == 1)).all()):
                raise ValueError(f"{name} boolean fields must contain only 0/1")
        return raw.to(dtype=dtype)
    except Exception as exc:  # pragma: no cover - defensive error context
        raise ValueError(f"{name} cannot be converted to a tensor") from exc


def resolve_keep_match_contract(config: Optional[Mapping[str, Any]] = None) -> str:
    """Resolve the versioned Physical Switch identity rule.

    Missing config intentionally retains the historical rule so loading an old
    checkpoint does not silently change its forward pass.
    """

    model = (config or {}).get("model") or {}
    value = model.get(
        "physical_switch_keep_match_contract", LEGACY_KEEP_MATCH_CONTRACT
    )
    value = str(value).strip()
    if value not in {
        LEGACY_KEEP_MATCH_CONTRACT,
        EXPLICIT_KEEP_MATCH_CONTRACT,
    }:
        raise ValueError(
            "model.physical_switch_keep_match_contract must be one of "
            f"{LEGACY_KEEP_MATCH_CONTRACT!r}, {EXPLICIT_KEEP_MATCH_CONTRACT!r}; "
            f"got {value!r}"
        )
    return value


def resolve_public_keep_input_contract(
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Resolve whether a model consumes a decision-layer identity object."""

    model = (config or {}).get("model") or {}
    value = model.get(
        "physical_switch_public_keep_input_contract",
        LEGACY_PUBLIC_KEEP_INPUT_CONTRACT,
    )
    value = str(value).strip()
    if value not in {
        LEGACY_PUBLIC_KEEP_INPUT_CONTRACT,
        EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    }:
        raise ValueError(
            "model.physical_switch_public_keep_input_contract must be one of "
            f"{LEGACY_PUBLIC_KEEP_INPUT_CONTRACT!r}, "
            f"{EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT!r}; got {value!r}"
        )
    return value


def explicit_public_keep_enabled(config: Optional[Mapping[str, Any]] = None) -> bool:
    """Return whether both sides of the explicit v2 contract are enabled."""

    return (
        resolve_keep_match_contract(config) == EXPLICIT_KEEP_MATCH_CONTRACT
        and resolve_public_keep_input_contract(config)
        == EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
    )


def _frontier_tensor(frontier_xys: Any, *, name: str = "frontier_xys") -> torch.Tensor:
    try:
        value = _as_tensor(frontier_xys, dtype=torch.float64, name=name)
    except ValueError:
        # Deployment callers sometimes pass frontier objects rather than a
        # pre-extracted coordinate matrix.  Keep this adapter local and pure;
        # no simulator/model dependency is introduced.
        rows = []
        for item in list(frontier_xys):
            candidate = item
            if isinstance(item, Mapping):
                candidate = item.get("centroid", item.get("xy", item))
            else:
                candidate = getattr(item, "centroid", item)
            if isinstance(candidate, Mapping):
                candidate = (candidate.get("x"), candidate.get("y"))
            else:
                candidate = (
                    getattr(candidate, "x", None),
                    getattr(candidate, "y", None),
                )
            try:
                rows.append([float(candidate[0]), float(candidate[1])])
            except Exception as exc:  # pragma: no cover - malformed caller
                raise ValueError(f"{name} contains a frontier without x/y") from exc
        value = (
            torch.empty((0, 2), dtype=torch.float64)
            if not rows
            else torch.as_tensor(rows, dtype=torch.float64)
        )
    if value.dim() != 2 or value.size(-1) < 2:
        raise ValueError(f"{name} must have shape [M,2] (or wider), got {tuple(value.shape)}")
    value = value[..., :2]
    if value.numel() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain finite coordinates")
    return value


def _target_tensor(target_xy: Any, num_robots: int) -> torch.Tensor:
    value = _as_tensor(target_xy, dtype=torch.float64, name="locked_target_xy")
    if value.dim() != 2 or tuple(value.shape) != (num_robots, 2):
        raise ValueError(
            "locked_target_xy must have shape [N,2], "
            f"got {tuple(value.shape)} for N={num_robots}"
        )
    return value


@dataclass(frozen=True)
class PublicKeepIdentity:
    """Immutable, auditable identity produced by the decision layer.

    Tensors are stored on CPU so the same object can be passed to scorer and
    decoder without device-dependent identity changes.  ``action_mask`` is
    retained as provenance and is checked again by every consumer.
    """

    public_keep_index: torch.Tensor
    public_same_mask: torch.Tensor
    locked_target_present: torch.Tensor
    action_mask: torch.Tensor
    nearest_index: torch.Tensor
    tolerance_m: float = 1.5
    keep_match_contract: str = EXPLICIT_KEEP_MATCH_CONTRACT
    input_contract: str = EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
    schema: str = PUBLIC_KEEP_SCHEMA
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Dataclass construction is intentionally validated.  Callers cannot
        # smuggle a Python list or a GPU tensor into the shared identity.
        object.__setattr__(
            self,
            "public_keep_index",
            _as_tensor(self.public_keep_index, dtype=torch.long, name="public_keep_index"),
        )
        object.__setattr__(
            self,
            "public_same_mask",
            _as_tensor(self.public_same_mask, dtype=torch.bool, name="public_same_mask"),
        )
        object.__setattr__(
            self,
            "locked_target_present",
            _as_tensor(
                self.locked_target_present,
                dtype=torch.bool,
                name="locked_target_present",
            ),
        )
        object.__setattr__(
            self,
            "action_mask",
            _as_tensor(self.action_mask, dtype=torch.bool, name="action_mask"),
        )
        object.__setattr__(
            self,
            "nearest_index",
            _as_tensor(self.nearest_index, dtype=torch.long, name="nearest_index"),
        )
        provenance = dict(self.provenance or {})
        provenance.setdefault("source", "decision_layer_public_frontier_identity")
        provenance.setdefault("teacher_labels_used", False)
        provenance.setdefault("teacher_scores_used", False)
        provenance.setdefault("measurement_mask_used", False)
        provenance.setdefault("after_state_used", False)
        if any(
            bool(provenance[key])
            for key in (
                "teacher_labels_used",
                "teacher_scores_used",
                "measurement_mask_used",
                "after_state_used",
            )
        ):
            raise ValueError(
                "public KEEP identity provenance cannot use labels, teacher "
                "scores, measurement masks, or after-state"
            )
        object.__setattr__(self, "provenance", provenance)
        validate_public_keep_identity(self)

    @property
    def public_keep_input_contract(self) -> str:
        """Alias used by checkpoint/evaluator metadata."""

        return self.input_contract

    @property
    def locked_target_valid(self) -> torch.Tensor:
        """Compatibility alias for consumers using the old name."""

        return self.locked_target_present

    @property
    def same_mask(self) -> torch.Tensor:
        """Short explicit-contract alias."""

        return self.public_same_mask

    @property
    def physical_switch_action_mask(self) -> torch.Tensor:
        """Explicit-contract alias for the deployment support mask."""

        return self.action_mask

    def to(self, device: torch.device | str) -> "PublicKeepIdentity":
        """Return a canonical copy; identity tensors intentionally stay on CPU.

        Consumers move individual tensors to their compute device after the
        shared CPU identity has been validated.  Accepting ``device`` keeps the
        object convenient in generic move-to-device code without allowing the
        scorer and decoder to hold device-dependent identity copies.
        """

        del device
        return PublicKeepIdentity(
            public_keep_index=self.public_keep_index,
            public_same_mask=self.public_same_mask,
            locked_target_present=self.locked_target_present,
            action_mask=self.action_mask,
            nearest_index=self.nearest_index,
            tolerance_m=self.tolerance_m,
            keep_match_contract=self.keep_match_contract,
            input_contract=self.input_contract,
            schema=self.schema,
            provenance=dict(self.provenance),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "public_keep_index": self.public_keep_index.clone(),
            "public_same_mask": self.public_same_mask.clone(),
            "same_mask": self.public_same_mask.clone(),
            "locked_target_present": self.locked_target_present.clone(),
            "action_mask": self.action_mask.clone(),
            "physical_switch_action_mask": self.action_mask.clone(),
            "nearest_index": self.nearest_index.clone(),
            "public_keep_nearest_index": self.nearest_index.clone(),
            "tolerance_m": float(self.tolerance_m),
            "physical_switch_keep_match_contract": self.keep_match_contract,
            "public_keep_input_contract": self.input_contract,
            "schema": self.schema,
            "provenance": dict(self.provenance),
        }

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]


def build_public_keep_identity(
    frontier_xys: Any,
    action_mask: Any,
    locked_target_xy: Any,
    locked_target_present: Any,
    *,
    tolerance_m: float = 1.5,
    keep_match_contract: str = EXPLICIT_KEEP_MATCH_CONTRACT,
    input_contract: str = EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    provenance: Optional[Mapping[str, Any]] = None,
) -> PublicKeepIdentity:
    """Build a public KEEP identity using only decision-time inputs.

    ``frontier_xys`` must be in the same world coordinate frame as
    ``locked_target_xy`` and retain the deployment public column order.
    """

    if str(keep_match_contract) != EXPLICIT_KEEP_MATCH_CONTRACT:
        raise ValueError(
            "build_public_keep_identity is only valid for "
            f"{EXPLICIT_KEEP_MATCH_CONTRACT}"
        )
    if str(input_contract) != EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT:
        raise ValueError(
            "build_public_keep_identity requires "
            f"{EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT}"
        )
    tolerance = float(tolerance_m)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance_m must be finite and non-negative")

    frontier = _frontier_tensor(frontier_xys)
    action = _as_tensor(action_mask, dtype=torch.bool, name="action_mask")
    if action.dim() != 2 or int(action.size(1)) != int(frontier.size(0)):
        raise ValueError(
            "action_mask must have shape [N,M] matching frontier_xys, got "
            f"{tuple(action.shape)} vs M={int(frontier.size(0))}"
        )
    num_robots, num_frontiers = map(int, action.shape)
    target = _target_tensor(locked_target_xy, num_robots)
    present = _as_tensor(
        locked_target_present, dtype=torch.bool, name="locked_target_present"
    )
    if present.dim() != 1 or int(present.numel()) != num_robots:
        raise ValueError(
            "locked_target_present must have shape [N], "
            f"got {tuple(present.shape)}"
        )
    if bool(present.any()) and not bool(torch.isfinite(target[present]).all()):
        raise ValueError("locked target coordinates must be finite when present")

    keep_index = torch.full((num_robots,), -1, dtype=torch.long)
    nearest_index = torch.full((num_robots,), -1, dtype=torch.long)
    same = torch.zeros((num_robots, num_frontiers), dtype=torch.bool)
    if num_frontiers:
        for robot_idx in range(num_robots):
            if not bool(present[robot_idx]):
                continue
            distances = torch.linalg.vector_norm(
                frontier - target[robot_idx].view(1, 2), dim=-1
            )
            # torch.argmin is stable for equal values and therefore implements
            # the frozen lowest-column tie rule.
            nearest = int(torch.argmin(distances).item())
            nearest_index[robot_idx] = nearest
            if float(distances[nearest].item()) <= tolerance and bool(
                action[robot_idx, nearest]
            ):
                keep_index[robot_idx] = nearest
                same[robot_idx, nearest] = True

    return PublicKeepIdentity(
        public_keep_index=keep_index,
        public_same_mask=same,
        locked_target_present=present,
        action_mask=action,
        nearest_index=nearest_index,
        tolerance_m=tolerance,
        keep_match_contract=str(keep_match_contract),
        input_contract=str(input_contract),
        provenance=dict(provenance or {}),
    )


def _identity_value(identity: Any, name: str, default: Any = None) -> Any:
    if isinstance(identity, PublicKeepIdentity):
        return getattr(identity, name, default)
    if isinstance(identity, Mapping):
        aliases = {
            "input_contract": ("input_contract", "public_keep_input_contract"),
            "keep_match_contract": ("keep_match_contract", "physical_switch_keep_match_contract"),
            "public_same_mask": ("public_same_mask", "same_mask"),
            "locked_target_present": (
                "locked_target_present",
                "locked_target_valid",
            ),
            "action_mask": ("action_mask", "physical_switch_action_mask"),
            "nearest_index": ("nearest_index", "public_keep_nearest_index"),
        }
        for key in aliases.get(name, (name,)):
            if key in identity:
                return identity[key]
        return default
    return getattr(identity, name, default)


def validate_public_keep_identity(
    identity: Any,
    *,
    action_mask: Any = None,
    expected_shape: Optional[tuple[int, int]] = None,
    require_explicit: bool = True,
) -> PublicKeepIdentity:
    """Validate an identity object and return a normalized dataclass.

    Validation is fail-closed: malformed one-hot masks, private KEEP encoded as
    column zero, action mismatches, or contract/provenance omissions raise
    instead of silently falling back to geometry.
    """

    if isinstance(identity, PublicKeepIdentity):
        normalized = identity
    else:
        fields = {
            "public_keep_index": _identity_value(identity, "public_keep_index"),
            "public_same_mask": _identity_value(identity, "public_same_mask"),
            "locked_target_present": _identity_value(identity, "locked_target_present"),
            "action_mask": _identity_value(identity, "action_mask"),
            "nearest_index": _identity_value(identity, "nearest_index", None),
            "tolerance_m": _identity_value(identity, "tolerance_m", 1.5),
            "keep_match_contract": _identity_value(
                identity, "keep_match_contract", EXPLICIT_KEEP_MATCH_CONTRACT
            ),
            "input_contract": _identity_value(
                identity, "input_contract", EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
            ),
            "schema": _identity_value(identity, "schema", PUBLIC_KEEP_SCHEMA),
            "provenance": _identity_value(identity, "provenance", {}),
        }
        if fields["nearest_index"] is None:
            fields["nearest_index"] = _as_tensor(
                fields["public_keep_index"],
                dtype=torch.long,
                name="public_keep_index",
            ).clone()
        normalized = PublicKeepIdentity(**fields)

    same = normalized.public_same_mask
    index = normalized.public_keep_index
    present = normalized.locked_target_present
    stored_action = normalized.action_mask
    nearest = normalized.nearest_index
    if same.dim() != 2 or stored_action.shape != same.shape:
        raise ValueError("public_same_mask and action_mask must both have shape [N,M]")
    n, m = map(int, same.shape)
    if index.dim() != 1 or present.dim() != 1 or nearest.dim() != 1:
        raise ValueError("public_keep_index/locked_target_present/nearest_index must have shape [N]")
    if index.numel() != n or present.numel() != n or nearest.numel() != n:
        raise ValueError("public identity row fields must match [N,M] mask")
    if expected_shape is not None and tuple(expected_shape) != (n, m):
        raise ValueError(
            f"public identity shape {(n, m)} does not match expected {tuple(expected_shape)}"
        )
    if action_mask is not None:
        external = _as_tensor(action_mask, dtype=torch.bool, name="action_mask")
        if tuple(external.shape) != (n, m) or not torch.equal(external, stored_action):
            raise ValueError("public identity action_mask disagrees with consumer action_mask")
    if require_explicit:
        if normalized.schema != PUBLIC_KEEP_SCHEMA:
            raise ValueError(f"unsupported public identity schema {normalized.schema!r}")
        if normalized.keep_match_contract != EXPLICIT_KEEP_MATCH_CONTRACT:
            raise ValueError("public identity keep-match contract is not nearest_then_action_v2")
        if normalized.input_contract != EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT:
            raise ValueError("public identity input contract is not decision_layer_explicit_v1")
    if bool((index < -1).any()) or bool((index >= m).any()):
        raise ValueError("public_keep_index must be -1 or a public column index")
    if bool((nearest < -1).any()) or bool((nearest >= m).any()):
        raise ValueError("nearest_index must be -1 or a public column index")
    if bool((same.sum(dim=1) > 1).any()):
        raise ValueError("public_same_mask must contain at most one TRUE per row")
    expected_same = torch.zeros_like(same)
    for row, col in enumerate(index.tolist()):
        if int(col) >= 0:
            if not bool(present[row]):
                raise ValueError("public KEEP index requires locked_target_present")
            if not bool(stored_action[row, int(col)]):
                raise ValueError("public KEEP index must be action-valid")
            if int(nearest[row]) != int(col):
                raise ValueError(
                    "public KEEP index must equal the audited nearest public column"
                )
            expected_same[row, int(col)] = True
        elif bool(same[row].any()):
            raise ValueError("private/unmatched KEEP must have an all-false public_same_mask")
    if not torch.equal(expected_same, same):
        raise ValueError("public_keep_index and public_same_mask disagree")
    return normalized


__all__ = [
    "LEGACY_KEEP_MATCH_CONTRACT",
    "EXPLICIT_KEEP_MATCH_CONTRACT",
    "LEGACY_PUBLIC_KEEP_INPUT_CONTRACT",
    "EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT",
    "PUBLIC_KEEP_SCHEMA",
    "PublicKeepIdentity",
    "build_public_keep_identity",
    "validate_public_keep_identity",
    "resolve_keep_match_contract",
    "resolve_public_keep_input_contract",
    "explicit_public_keep_enabled",
]
