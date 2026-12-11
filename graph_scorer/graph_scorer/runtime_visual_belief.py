"""Causal decision-time visual world belief for closed-loop inference.

The offline collector stores one fused team belief on every training sample.
Deployment must construct the same object from RGB-D frames that have already
arrived at the server; omitting it makes spatial-completion checkpoints either
fail at runtime or run under a train/serve input mismatch.

This module intentionally supports only the deployable SegFormer source.
Habitat ground-truth semantics remain confined to the explicit G4 oracle path
in the collector and cannot be enabled here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

from graph_scorer.visual_world_belief import (
    FrozenSegFormerEncoder,
    FrozenVisualEncoder,
    TeamWorldBeliefFuser,
    resolve_world_belief_alias,
    validate_world_belief_snapshot,
)


VISUAL_RUNTIME_CONTRACT_SCHEMA = "visual_runtime_contract.v1"
_VISUAL_HASH_FIELDS = (
    "encoder_checkpoint_sha256",
    "ontology_sha256",
    "mapping_sha256",
    "segformer_mapping_sha256",
    "feature_bottleneck_sha256",
)


def _contract_digest(value: Mapping[str, Any]) -> str:
    payload = {
        str(key): item
        for key, item in value.items()
        if str(key) != "contract_sha256"
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_visual_runtime_contract(
    contract: Mapping[str, Any],
    *,
    encoder: Optional[FrozenVisualEncoder] = None,
    patch_size: Optional[int] = None,
    patch_resolution_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate provenance and optionally bind it to the live runtime."""

    normalized = dict(contract)
    if normalized.get("schema") != VISUAL_RUNTIME_CONTRACT_SCHEMA:
        raise ValueError("unsupported visual runtime contract schema")
    if normalized.get("semantic_source") != "segformer":
        raise ValueError("deployment visual runtime contract must use SegFormer")
    if normalized.get("deployment_allowed") is not True:
        raise ValueError("visual runtime contract is not deployment-allowed")
    if int(normalized.get("sample_count", 0)) <= 0:
        raise ValueError("visual runtime contract sample_count must be positive")
    for name in _VISUAL_HASH_FIELDS:
        value = normalized.get(name)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"visual runtime contract has invalid {name}")
    feature_channels = int(normalized.get("feature_channels", 0))
    semantic_channels = int(normalized.get("semantic_channels", 0))
    contract_patch_size = int(normalized.get("spatial_patch_size", 0))
    contract_patch_resolution = float(
        normalized.get("spatial_patch_resolution_m", 0.0)
    )
    if min(feature_channels, semantic_channels, contract_patch_size) <= 0:
        raise ValueError("visual runtime contract dimensions must be positive")
    if (
        not np.isfinite(contract_patch_resolution)
        or contract_patch_resolution <= 0.0
    ):
        raise ValueError("visual runtime contract patch resolution is invalid")
    expected_digest = _contract_digest(normalized)
    if normalized.get("contract_sha256") != expected_digest:
        raise ValueError("visual runtime contract hash is not reproducible")

    if encoder is not None:
        live_values = {
            "encoder_checkpoint_sha256": encoder.checkpoint_sha256,
            "ontology_sha256": encoder.ontology_sha256,
            "mapping_sha256": encoder.mapping_sha256,
            "segformer_mapping_sha256": encoder.segformer_mapping_sha256,
            "feature_bottleneck_sha256": encoder.feature_bottleneck_sha256,
            "feature_channels": int(encoder.feature_channels),
            "semantic_channels": int(encoder.semantic_channels),
        }
        for name, live_value in live_values.items():
            if normalized.get(name) != live_value:
                raise ValueError(
                    f"live visual runtime {name} differs from training contract"
                )
    if patch_size is not None and int(patch_size) != contract_patch_size:
        raise ValueError("live spatial patch size differs from training contract")
    if patch_resolution_m is not None and not np.isclose(
        float(patch_resolution_m), contract_patch_resolution, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(
            "live spatial patch resolution differs from training contract"
        )
    return normalized


def build_visual_runtime_contract(
    samples: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Derive one immutable deployment-input contract from training samples."""

    common: Optional[Dict[str, Any]] = None
    sample_count = 0
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise ValueError("visual runtime contract samples must be mappings")
        world = resolve_world_belief_alias(sample, required=True)
        assert world is not None
        validate_world_belief_snapshot(world)
        sources = {
            str(record.get("semantic_source", ""))
            for record in world.get("frame_provenance", ())
            if isinstance(record, Mapping)
        }
        if sources != {"segformer"}:
            raise ValueError(
                "deployment training samples must contain only SegFormer semantics"
            )
        targets = sample.get("spatial_completion_targets")
        if not isinstance(targets, Mapping):
            raise ValueError("visual training sample lacks spatial completion targets")
        hidden_count = torch.as_tensor(targets.get("hidden_cell_count"))
        if hidden_count.dim() != 4 or int(hidden_count.shape[-1]) != int(
            hidden_count.shape[-2]
        ):
            raise ValueError("spatial target bins must be square [N,M,H,W]")
        patch_resolution = float(
            (targets.get("label_provenance") or {}).get(
                "patch_resolution_m", 0.0
            )
        )
        current = {
            **{name: str(world.get(name, "")) for name in _VISUAL_HASH_FIELDS},
            "feature_channels": int(world.get("feature_channels", 0)),
            "semantic_channels": int(world.get("semantic_channels", 0)),
            "spatial_patch_size": int(hidden_count.shape[-1]),
            "spatial_patch_resolution_m": patch_resolution,
        }
        if common is None:
            common = current
        elif current != common:
            drift = sorted(
                name for name in current if current[name] != common.get(name)
            )
            raise ValueError(
                f"visual training samples have runtime-contract drift: {drift}"
            )
        sample_count += 1
    if common is None or sample_count <= 0:
        raise ValueError("cannot build a visual runtime contract from no samples")
    contract = {
        "schema": VISUAL_RUNTIME_CONTRACT_SCHEMA,
        "semantic_source": "segformer",
        "deployment_allowed": True,
        "sample_count": int(sample_count),
        **common,
    }
    contract["contract_sha256"] = _contract_digest(contract)
    return validate_visual_runtime_contract(contract)


def load_visual_runtime_contract(path: str | Path) -> Dict[str, Any]:
    value = json.loads(
        Path(path).expanduser().resolve().read_text(encoding="utf-8")
    )
    if not isinstance(value, Mapping):
        raise ValueError("visual runtime contract JSON must contain an object")
    return validate_visual_runtime_contract(value)


def load_runtime_segformer_encoder(
    checkpoint: str | Path,
    ontology_json: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> FrozenSegFormerEncoder:
    """Load a local frozen SegFormer under the collector's ontology contract."""

    ontology_path = Path(ontology_json).expanduser().resolve()
    payload = json.loads(ontology_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("visual ontology JSON must contain an object")
    common_mapping_sha256 = payload.get("mapping_sha256")
    segformer_mapping_sha256 = payload.get("segformer_mapping_sha256")
    if (
        not isinstance(common_mapping_sha256, str)
        or len(common_mapping_sha256) != 64
    ):
        raise ValueError("visual ontology JSON requires common mapping_sha256")
    if (
        not isinstance(segformer_mapping_sha256, str)
        or len(segformer_mapping_sha256) != 64
    ):
        raise ValueError("visual ontology JSON requires segformer_mapping_sha256")
    return FrozenSegFormerEncoder(
        checkpoint,
        ontology_names=payload.get("ontology_names", ()),
        class_to_ontology=payload.get("class_to_ontology", ()),
        common_mapping_sha256=common_mapping_sha256,
        segformer_mapping_sha256=segformer_mapping_sha256,
        device=device,
    )


def causal_segformer_frames(
    snapshot: Mapping[str, Any],
    robot_names: Sequence[str],
    encoder: FrozenVisualEncoder,
) -> list[dict[str, Any]]:
    """Extract only server-arrived natural RGB-D frames from one snapshot."""

    frames: list[dict[str, Any]] = []
    agents = snapshot.get("agents", {})
    if not isinstance(agents, Mapping):
        return frames
    for robot_name in robot_names:
        agent = agents.get(robot_name, {})
        if not isinstance(agent, Mapping):
            continue
        candidates = list(agent.get("intermediate_visual_frames", []) or [])
        candidates.append(agent)
        for frame_index, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                continue
            rgb = candidate.get("rgb")
            depth = candidate.get("depth")
            provenance_value = candidate.get("visual_provenance")
            if (
                rgb is None
                or depth is None
                or not isinstance(provenance_value, Mapping)
            ):
                continue
            provenance = dict(provenance_value)
            base_frame_id = str(provenance.get("frame_id", frame_index))
            capture_time_s = float(provenance["capture_time_s"])
            arrival_time_s = float(provenance["server_arrival_time_s"])
            provenance.update(
                {
                    # Step-local frame indices repeat.  Causal timestamps make
                    # the encoder/fuser cache identity physical and unique.
                    "frame_id": (
                        f"{robot_name}:{capture_time_s:.9f}:"
                        f"{arrival_time_s:.9f}:{base_frame_id}"
                    ),
                    "robot_id": str(robot_name),
                    "semantic_source": "segformer",
                    "encoder_checkpoint_sha256": encoder.checkpoint_sha256,
                    "ontology_sha256": encoder.ontology_sha256,
                    "mapping_sha256": encoder.mapping_sha256,
                }
            )
            # Preserve the delivery pose attached to this physical frame.
            # Historical frames can legitimately be reused in later decision
            # snapshots; rebinding them to the latest agent pose would mutate
            # their provenance and cache identity diagnostics.
            provenance.setdefault(
                "server_pose",
                tuple(
                    float(value)
                    for value in agent.get("pose", (0.0, 0.0, 0.0))
                ),
            )
            frames.append(
                {
                    "rgb": np.asarray(rgb).copy(),
                    "depth": np.asarray(depth).copy(),
                    "provenance": provenance,
                }
            )
    return frames


class RuntimeVisualWorldBelief:
    """Maintain causal visual history and fuse one team belief per decision."""

    def __init__(self, encoder: FrozenVisualEncoder) -> None:
        self.encoder = encoder
        self._scene_id = "<uninitialized>"
        self._frames_by_id: Dict[str, dict[str, Any]] = {}
        self._fuser = self._new_fuser()
        self._prior_encoder_call_count = 0

    @classmethod
    def from_segformer(
        cls,
        checkpoint: str | Path,
        ontology_json: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "RuntimeVisualWorldBelief":
        return cls(
            load_runtime_segformer_encoder(
                checkpoint,
                ontology_json,
                device=device,
            )
        )

    def _new_fuser(self) -> TeamWorldBeliefFuser:
        return TeamWorldBeliefFuser(
            feature_channels=int(self.encoder.feature_channels),
            semantic_channels=int(self.encoder.semantic_channels),
            encoder=self.encoder,
            allow_gt_g4_oracle=False,
        )

    def reset(self, scene_id: str) -> None:
        """Start a scene without allowing frame/cache identity to cross scenes."""

        normalized = str(scene_id).strip()
        if not normalized:
            raise ValueError("runtime visual scene_id must not be empty")
        self._prior_encoder_call_count += int(self._fuser.encoder_call_count)
        self._scene_id = normalized
        self._frames_by_id.clear()
        self._fuser = self._new_fuser()

    @property
    def frame_count(self) -> int:
        return len(self._frames_by_id)

    @property
    def encoder_call_count(self) -> int:
        return self._prior_encoder_call_count + int(
            self._fuser.encoder_call_count
        )

    def build(
        self,
        snapshot: Mapping[str, Any],
        robot_names: Sequence[str],
        *,
        decision_id: str | int,
    ) -> Dict[str, Any]:
        """Fuse the deployment belief visible at one decision boundary."""

        for frame in causal_segformer_frames(snapshot, robot_names, self.encoder):
            frame_id = str(frame["provenance"]["frame_id"])
            self._frames_by_id[frame_id] = frame
        if not self._frames_by_id:
            raise ValueError(
                "visual world-belief runtime received no server-arrived RGB-D frames"
            )
        return self._fuse(snapshot, decision_id, list(self._frames_by_id.values()))

    def build_map_only(
        self,
        snapshot: Mapping[str, Any],
        robot_names: Sequence[str],
        *,
        decision_id: str | int,
    ) -> Dict[str, Any]:
        """Fuse the same belief from the hard map alone, with no camera frame.

        Used by the camera_off intervention in the Lite environment, where no
        RGB-D frame is rendered; every camera-derived field is zero.
        """

        del robot_names
        return self._fuse(snapshot, decision_id, [])

    def _fuse(
        self,
        snapshot: Mapping[str, Any],
        decision_id: str | int,
        frames: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        hard_map = snapshot.get("global_map")
        if hard_map is None:
            raise ValueError("visual world-belief runtime requires global_map")
        resolution_value = snapshot.get("map_resolution", snapshot.get("_res"))
        if resolution_value is None:
            raise ValueError("visual world-belief runtime requires map_resolution")
        origin_value = snapshot.get("map_origin_xy")
        if origin_value is None:
            origin_x = snapshot.get("_ox")
            origin_y = snapshot.get("_oy")
            if origin_x is None or origin_y is None:
                raise ValueError("visual world-belief runtime requires map_origin_xy")
            origin_value = (origin_x, origin_y)
        snapshot_time_s = float(snapshot.get("time_seconds", 0.0))
        snapshot_id = f"{self._scene_id}:{decision_id}:{snapshot_time_s:.9f}"
        return self._fuser.fuse_snapshot(
            snapshot_id=snapshot_id,
            snapshot_time_s=snapshot_time_s,
            hard_map=torch.as_tensor(hard_map),
            frames=list(frames),
            map_resolution_m=float(resolution_value),
            map_origin_xy=origin_value,
            ontology_sha256=self.encoder.ontology_sha256,
            mapping_sha256=self.encoder.mapping_sha256,
        )


__all__ = [
    "RuntimeVisualWorldBelief",
    "VISUAL_RUNTIME_CONTRACT_SCHEMA",
    "build_visual_runtime_contract",
    "causal_segformer_frames",
    "load_runtime_segformer_encoder",
    "load_visual_runtime_contract",
    "validate_visual_runtime_contract",
]
