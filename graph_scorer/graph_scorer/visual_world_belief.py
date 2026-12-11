"""Snapshot-level causal RGB-D/semantic world belief and lazy pair crops.

The server fuses each natural-motion frame once into one team belief per
decision snapshot.  Training samples store that belief plus lightweight frame
provenance; robot--frontier patches are materialized only when a model or a
visualizer asks for them.  Predicted completion maps are intentionally absent
from this module and therefore cannot be written back to the hard map.
"""

from __future__ import annotations

import hashlib
import json
import math
import os as _os_vis
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


WORLD_BELIEF_SCHEMA = "visual_world_belief.v1"
WORLD_BELIEF_INPUT_SOURCE = "decision_time_team_belief"
SEMANTIC_SOURCES = {"none", "segformer", "habitat_gt_g4_oracle"}
VISUAL_FEATURE_BOTTLENECK_CHANNELS = 16
SEMANTIC_ONTOLOGY_CHANNELS = 16
FEATURE_BOTTLENECK_SCHEMA = "segformer_feature_channel_pool.v1"
GEOMETRY_PATCH_CHANNELS = (
    "known_free",
    "known_occupied",
    "unknown",
    "height",
    "view_count",
    "age",
    "path_tube",
)


class FrozenVisualEncoder(Protocol):
    checkpoint_sha256: str
    ontology_sha256: str
    mapping_sha256: str
    feature_channels: int
    semantic_channels: int

    def encode(self, rgb: torch.Tensor) -> Mapping[str, torch.Tensor]:
        """Return feature/semantic tensors for one RGB frame."""


def _hash_checkpoint_path(path: Path) -> str:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"encoder checkpoint has no files: {path}")
    for item in files:
        relative = item.name if path.is_file() else item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def fixed_width_feature_bottleneck(
    feature: torch.Tensor,
    *,
    output_channels: int = VISUAL_FEATURE_BOTTLENECK_CHANNELS,
) -> torch.Tensor:
    """Deterministically pool a dense encoder feature to a frozen width.

    This bottleneck is parameter-free so collection does not depend on an
    untracked randomly initialized projection.  Adaptive channel pooling keeps
    the 16-channel scorer contract identical across SegFormer variants.
    """

    value = torch.as_tensor(feature)
    if value.dim() != 3:
        raise ValueError("dense visual feature must have shape [C,H,W]")
    channels, height, width = map(int, value.shape)
    output_channels = int(output_channels)
    if channels <= 0 or output_channels <= 0:
        raise ValueError("feature bottleneck channel counts must be positive")
    if not value.is_floating_point():
        value = value.to(torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise ValueError("dense visual feature must be finite")
    if channels == output_channels:
        return value
    pixels = value.permute(1, 2, 0).reshape(height * width, 1, channels)
    pooled = F.adaptive_avg_pool1d(pixels, output_channels)
    return pooled.reshape(height, width, output_channels).permute(2, 0, 1)


def build_habitat_gt_g4_mapping(
    *,
    ontology_names: Sequence[str],
    instance_to_category: Mapping[int, str],
    category_to_ontology: Mapping[str, int | str],
    habitat_asset_mapping_sha256: str,
    common_mapping_sha256: str,
) -> Dict[str, Any]:
    """Build a frozen, fail-closed Habitat-instance to ontology contract.

    The per-scene instance mapping is deliberately separate from the
    SegFormer class remap, while both reference the same common ontology
    artifact hash.  A G4 run must cover every category declared by the
    validated Habitat descriptor; silently treating an unmapped visible
    instance as background would make the oracle comparison invalid.
    """

    names = tuple(str(name).strip() for name in ontology_names)
    if len(names) != SEMANTIC_ONTOLOGY_CHANNELS or any(not name for name in names):
        raise ValueError(
            f"G4 ontology must contain {SEMANTIC_ONTOLOGY_CHANNELS} non-empty classes"
        )
    if len(set(names)) != len(names):
        raise ValueError("G4 ontology names must be unique")
    ontology_index = {name: index for index, name in enumerate(names)}

    def normalize_category(value: Any) -> str:
        return " ".join(
            str(value).strip().casefold().replace("_", " ").split()
        )

    normalized_category_targets: Dict[str, int] = {}
    for raw_category, raw_target in category_to_ontology.items():
        category = normalize_category(raw_category)
        if not category or category in normalized_category_targets:
            raise ValueError("Habitat category mapping contains an empty/duplicate category")
        if isinstance(raw_target, bool):
            raise ValueError("Habitat category ontology target cannot be boolean")
        if isinstance(raw_target, str):
            target_name = raw_target.strip()
            if target_name not in ontology_index:
                raise ValueError(
                    f"Habitat category {raw_category!r} targets unknown ontology {target_name!r}"
                )
            target = ontology_index[target_name]
        else:
            target = int(raw_target)
        if target < 0 or target >= len(names):
            raise ValueError(
                f"Habitat category {raw_category!r} has invalid ontology index {target}"
            )
        normalized_category_targets[category] = target

    instance_mapping: Dict[int, int] = {}
    missing_categories = set()
    for raw_instance_id, raw_category in instance_to_category.items():
        if isinstance(raw_instance_id, bool):
            raise ValueError("Habitat semantic instance ID cannot be boolean")
        instance_id = int(raw_instance_id)
        if instance_id <= 0 or instance_id != raw_instance_id:
            raise ValueError("Habitat semantic instance IDs must be positive integers")
        category = normalize_category(raw_category)
        if not category:
            raise ValueError(f"Habitat semantic instance {instance_id} has an empty category")
        if category not in normalized_category_targets:
            missing_categories.add(str(raw_category).strip())
            continue
        instance_mapping[instance_id] = normalized_category_targets[category]
    if missing_categories:
        raise ValueError(
            "Habitat descriptor categories lack frozen ontology mapping: "
            + ", ".join(sorted(missing_categories))
        )
    if not instance_mapping:
        raise ValueError("Habitat GT mapping contains no semantic instances")
    asset_hash = _hash(
        "habitat_asset_mapping_sha256", habitat_asset_mapping_sha256
    )
    mapping_payload = {
        "schema": "habitat_gt_g4_mapping.v1",
        "ontology_names": list(names),
        "instance_to_ontology": {
            str(instance_id): int(target)
            for instance_id, target in sorted(instance_mapping.items())
        },
        "habitat_asset_mapping_sha256": asset_hash,
    }
    return {
        **mapping_payload,
        "ontology_sha256": _sha256_json(list(names)),
        "mapping_sha256": _hash(
            "common_mapping_sha256", common_mapping_sha256
        ),
        "habitat_instance_mapping_sha256": _sha256_json(mapping_payload),
    }


def habitat_gt_instance_ids_to_probability(
    instance_ids: torch.Tensor,
    *,
    instance_to_ontology: Mapping[int | str, int],
    semantic_channels: int = SEMANTIC_ONTOLOGY_CHANNELS,
    unmapped_instance_ontology_index: Optional[int] = None,
) -> torch.Tensor:
    """Convert one validated Habitat instance image to ontology probability.

    Background ID 0 is represented by a uniform distribution, yielding zero
    semantic confidence in the fuser.  Every non-zero visible ID must have an
    explicit descriptor-to-ontology mapping.
    """

    raw = torch.as_tensor(instance_ids)
    if raw.dim() != 2:
        raise ValueError("Habitat GT semantic observation must be a 2-D image")
    if raw.dtype.is_floating_point:
        if not bool(torch.isfinite(raw).all()) or not bool(torch.equal(raw, raw.round())):
            raise ValueError("Habitat GT semantic IDs must be finite integers")
    ids = raw.to(torch.int64)
    if bool((ids < 0).any()):
        raise ValueError("Habitat GT semantic IDs must be non-negative")
    channels = int(semantic_channels)
    if channels <= 1:
        raise ValueError("Habitat GT semantic conversion needs at least two classes")
    visible = sorted(int(value) for value in torch.unique(ids).tolist() if int(value) != 0)
    normalized_mapping = {int(key): int(value) for key, value in instance_to_ontology.items()}
    missing = [instance_id for instance_id in visible if instance_id not in normalized_mapping]
    if missing:
        if unmapped_instance_ontology_index is None:
            raise ValueError(
                f"visible Habitat semantic IDs lack ontology mapping: {missing}"
            )
        if isinstance(unmapped_instance_ontology_index, bool):
            raise ValueError("unmapped Habitat fallback cannot be boolean")
        fallback = int(unmapped_instance_ontology_index)
        if fallback < 0 or fallback >= channels:
            raise ValueError("unmapped Habitat fallback ontology index is invalid")
        normalized_mapping.update(
            {instance_id: fallback for instance_id in missing}
        )
    invalid_targets = [
        target
        for target in normalized_mapping.values()
        if target < 0 or target >= channels
    ]
    if invalid_targets:
        raise ValueError("Habitat instance mapping contains an invalid ontology target")
    probability = torch.full(
        (channels, *ids.shape),
        1.0 / float(channels),
        dtype=torch.float32,
    )
    for instance_id in visible:
        mask = ids == instance_id
        probability[:, mask] = 0.0
        probability[normalized_mapping[instance_id], mask] = 1.0
    return probability


class FrozenSegFormerEncoder(nn.Module):
    """Local-checkpoint SegFormer adapter with a frozen ontology remap.

    The class imports ``transformers`` only when instantiated.  Production
    runs must provide an on-disk checkpoint; implicit network downloads are
    disabled so encoder provenance cannot change during collection.  Both the
    common cross-source mapping hash and the SegFormer-specific remap hash are
    required and verified separately.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        ontology_names: Sequence[str],
        class_to_ontology: Sequence[int],
        common_mapping_sha256: str,
        segformer_mapping_sha256: str,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        try:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        except ImportError as exc:
            raise RuntimeError(
                "FrozenSegFormerEncoder requires the transformers package"
            ) from exc
        self.processor = SegformerImageProcessor.from_pretrained(
            str(checkpoint_path), local_files_only=True
        )
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            str(checkpoint_path), local_files_only=True
        ).to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = torch.device(device)
        self.native_feature_channels = int(self.model.config.hidden_sizes[-1])
        self.feature_channels = VISUAL_FEATURE_BOTTLENECK_CHANNELS
        self.semantic_channels = len(tuple(ontology_names))
        self.ontology_names = tuple(str(name) for name in ontology_names)
        if not self.ontology_names or len(set(self.ontology_names)) != len(self.ontology_names):
            raise ValueError("ontology_names must be non-empty and unique")
        if self.semantic_channels != SEMANTIC_ONTOLOGY_CHANNELS:
            raise ValueError(
                f"visual completion ontology must contain {SEMANTIC_ONTOLOGY_CHANNELS} classes"
            )
        mapping = torch.as_tensor(class_to_ontology, dtype=torch.long)
        num_labels = int(self.model.config.num_labels)
        if mapping.shape != (num_labels,):
            raise ValueError(
                f"class_to_ontology must contain {num_labels} entries"
            )
        if bool((mapping < 0).any()) or bool((mapping >= len(self.ontology_names)).any()):
            raise ValueError("class_to_ontology contains an invalid ontology id")
        remap = torch.zeros((len(self.ontology_names), num_labels), dtype=torch.float32)
        for source, target in enumerate(mapping.tolist()):
            remap[target, source] = 1.0
        self.register_buffer("ontology_remap", remap, persistent=True)
        mapping_payload = {
            "ontology_names": list(self.ontology_names),
            "class_to_ontology": mapping.tolist(),
        }
        self.checkpoint_sha256 = _hash_checkpoint_path(checkpoint_path)
        self.ontology_sha256 = _sha256_json(list(self.ontology_names))
        computed_segformer_mapping_sha256 = _sha256_json(mapping_payload)
        if _hash(
            "segformer_mapping_sha256", segformer_mapping_sha256
        ) != computed_segformer_mapping_sha256:
            raise ValueError(
                "SegFormer mapping hash does not match class_to_ontology"
            )
        self.segformer_mapping_sha256 = computed_segformer_mapping_sha256
        self.mapping_sha256 = _hash(
            "common_mapping_sha256", common_mapping_sha256
        )
        self.feature_bottleneck_sha256 = _sha256_json(
            {
                "schema": FEATURE_BOTTLENECK_SCHEMA,
                "native_channels": self.native_feature_channels,
                "output_channels": self.feature_channels,
                "parameter_free": True,
            }
        )

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor) -> Mapping[str, torch.Tensor]:
        rgb = torch.as_tensor(rgb).detach().cpu()
        if rgb.dim() != 3 or int(rgb.shape[0]) != 3:
            raise ValueError("SegFormer rgb input must have shape [3,H,W]")
        height, width = map(int, rgb.shape[-2:])
        if rgb.dtype != torch.uint8:
            if not bool(torch.isfinite(rgb.to(torch.float32)).all()):
                raise ValueError("SegFormer rgb input must be finite")
            rgb = (rgb.to(torch.float32).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        image = rgb.permute(1, 2, 0).numpy()
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        logits = F.interpolate(
            outputs.logits,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0]
        source_probability = torch.softmax(logits, dim=0)
        semantic_probability = torch.einsum(
            "os,shw->ohw", self.ontology_remap.to(source_probability), source_probability
        )
        mapped_mass = semantic_probability.sum(dim=0, keepdim=True)
        semantic_probability = semantic_probability / mapped_mass.clamp_min(1.0e-8)
        feature = outputs.hidden_states[-1][0]
        feature = fixed_width_feature_bottleneck(feature)
        feature = F.interpolate(
            feature.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0]
        entropy = -(
            semantic_probability.clamp_min(1.0e-8).log() * semantic_probability
        ).sum(dim=0, keepdim=True) / max(math.log(len(self.ontology_names)), 1.0)
        return {
            "feature": feature.detach().cpu(),
            "semantic_probability": semantic_probability.detach().cpu(),
            "semantic_entropy": entropy.detach().cpu(),
        }


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _content_signature(value: Any) -> Any:
    """Return a JSON-safe, byte-sensitive signature for cache/alias checks."""

    if isinstance(value, torch.Tensor) or (
        hasattr(value, "shape") and hasattr(value, "dtype")
    ):
        tensor = torch.as_tensor(value).detach().cpu().contiguous()
        raw = tensor.view(torch.uint8).numpy().tobytes()
        return {
            "kind": "tensor",
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    if isinstance(value, Mapping):
        return {
            str(key): _content_signature(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_content_signature(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"kind": "repr", "value": repr(value)}


def _values_bit_equal(left: Any, right: Any) -> bool:
    """Deep equality that compares tensor payloads bit-for-bit."""

    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(_values_bit_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return False
        return len(left) == len(right) and all(
            _values_bit_equal(a, b) for a, b in zip(left, right)
        )
    tensor_like = lambda value: isinstance(value, torch.Tensor) or (
        hasattr(value, "shape") and hasattr(value, "dtype")
    )
    if tensor_like(left) or tensor_like(right):
        if not tensor_like(left) or not tensor_like(right):
            return False
        left_tensor = torch.as_tensor(left).detach().cpu()
        right_tensor = torch.as_tensor(right).detach().cpu()
        return (
            left_tensor.dtype == right_tensor.dtype
            and tuple(left_tensor.shape) == tuple(right_tensor.shape)
            and torch.equal(left_tensor, right_tensor)
        )
    return left == right


_SEMANTIC_BELIEF_PAYLOAD_FIELDS = frozenset(
    {
        "semantic_probability",
        "semantic_entropy",
        "A_sem",
        "C_sem",
    }
)


def _world_belief_aliases_semantic_blind_equal(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> bool:
    """Compare aliases without indexing semantic tensors.

    The top-level snapshot contract and every non-semantic belief field remain
    bit-exact.  Semantic keys are filtered by name before either mapping is
    indexed, so a disabled semantic arm cannot observe even a lazy/proxy
    semantic payload as a side effect of alias validation.
    """

    if set(left) != set(right):
        return False
    for key in left:
        if key != "belief":
            if not _values_bit_equal(left[key], right[key]):
                return False
            continue
        left_belief = left[key]
        right_belief = right[key]
        if not isinstance(left_belief, Mapping) or not isinstance(
            right_belief, Mapping
        ):
            return False
        left_names = set(left_belief) - _SEMANTIC_BELIEF_PAYLOAD_FIELDS
        right_names = set(right_belief) - _SEMANTIC_BELIEF_PAYLOAD_FIELDS
        if left_names != right_names:
            return False
        if not all(
            _values_bit_equal(left_belief[name], right_belief[name])
            for name in left_names
        ):
            return False
    return True


def _protocol_payload(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    names = (
        "schema",
        "input_source",
        "snapshot_id",
        "snapshot_time_s",
        "map_resolution_m",
        "map_origin_xy",
        "map_shape",
        "hard_map_sha256",
        "ontology_sha256",
        "mapping_sha256",
        "segformer_mapping_sha256",
        "encoder_checkpoint_sha256",
        "feature_bottleneck_sha256",
        "feature_channels",
        "semantic_channels",
        "frame_ids",
    )
    return {name: snapshot[name] for name in names}


def resolve_world_belief_alias(
    container: Mapping[str, Any], *, required: bool = False,
    semantic_blind: bool = False,
) -> Optional[Mapping[str, Any]]:
    """Resolve the canonical visual belief or the ``semantic_belief`` alias.

    The default remains a full bitwise alias comparison.  ``semantic_blind``
    is reserved for a scorer arm whose semantic input gate is hard-disabled;
    it still compares the complete non-semantic snapshot contract.
    """

    if not isinstance(semantic_blind, bool):
        raise TypeError("semantic_blind must be boolean")

    visual = container.get("visual_world_belief")
    semantic = container.get("semantic_belief")
    if visual is None and semantic is None:
        if required:
            raise KeyError("visual_world_belief/semantic_belief is required")
        return None
    if visual is not None and not isinstance(visual, Mapping):
        raise ValueError("visual_world_belief must be a mapping")
    if semantic is not None and not isinstance(semantic, Mapping):
        raise ValueError("semantic_belief must be a mapping")
    if visual is not None and semantic is not None and visual is not semantic:
        aliases_equal = (
            _world_belief_aliases_semantic_blind_equal(visual, semantic)
            if semantic_blind
            else _values_bit_equal(visual, semantic)
        )
        if not aliases_equal:
            raise ValueError("visual_world_belief and semantic_belief aliases disagree")
    return visual if visual is not None else semantic


def _finite(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _hash(name: str, value: Any, *, required: bool = True) -> str:
    result = "" if value is None else str(value)
    if required and len(result) != 64:
        raise ValueError(f"{name} must be a 64-character SHA256")
    if result and any(character not in "0123456789abcdef" for character in result.lower()):
        raise ValueError(f"{name} is not hexadecimal")
    return result.lower()


def _validate_frame_provenance(record: Mapping[str, Any], *, snapshot_time_s: float) -> Dict[str, Any]:
    required = {
        "frame_id", "robot_id", "capture_time_s", "server_arrival_time_s",
        "decision_time_s", "source", "branch_phase", "candidate_triggered",
        "contains_branch_after", "contains_hidden_truth", "intrinsics",
        "camera_to_world", "robot_pose", "server_pose", "semantic_source",
    }
    missing = sorted(required - set(record))
    if missing:
        raise KeyError(f"visual frame provenance missing {missing}")
    capture = _finite("capture_time_s", record["capture_time_s"])
    arrival = _finite("server_arrival_time_s", record["server_arrival_time_s"])
    decision = _finite("decision_time_s", record["decision_time_s"])
    if capture > arrival + 1.0e-9 or arrival > decision + 1.0e-9:
        raise ValueError("visual frame is not causally available at decision time")
    if decision > snapshot_time_s + 1.0e-9:
        raise ValueError("visual frame decision time is after the snapshot")
    if str(record["source"]) != "natural_motion_history":
        raise ValueError("visual inputs must come from natural motion history")
    if str(record["branch_phase"]) != "pre_decision":
        raise ValueError("branch-after frames are forbidden")
    if bool(record["candidate_triggered"]):
        raise ValueError("candidate-triggered/free-view frames are forbidden")
    if bool(record["contains_branch_after"]) or bool(record["contains_hidden_truth"]):
        raise ValueError("branch-after/hidden truth cannot enter visual inputs")
    intrinsics = torch.as_tensor(record["intrinsics"], dtype=torch.float64)
    extrinsics = torch.as_tensor(record["camera_to_world"], dtype=torch.float64)
    if intrinsics.shape != (3, 3) or extrinsics.shape != (4, 4):
        raise ValueError("intrinsics/camera_to_world must be [3,3]/[4,4]")
    if not bool(torch.isfinite(intrinsics).all()) or not bool(torch.isfinite(extrinsics).all()):
        raise ValueError("camera calibration must be finite")
    robot_pose = torch.as_tensor(record["robot_pose"], dtype=torch.float64).reshape(-1)
    server_pose = torch.as_tensor(record["server_pose"], dtype=torch.float64).reshape(-1)
    if (
        robot_pose.numel() != 3
        or server_pose.numel() != 3
        or not bool(torch.isfinite(robot_pose).all())
        or not bool(torch.isfinite(server_pose).all())
    ):
        raise ValueError("robot_pose/server_pose must contain finite x/y/yaw")
    homogeneous_row = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], dtype=torch.float64
    )
    if not torch.allclose(
        extrinsics[3], homogeneous_row, rtol=0.0, atol=1.0e-6
    ):
        raise ValueError("camera_to_world must have a valid homogeneous row")
    # Bind every rendered frame to the physical pose at capture time, not to
    # the potentially stale server pose.  Otherwise a fixed camera stream can
    # pass validation merely because its matrix contains finite numbers.  The
    # vertical translation is intentionally unconstrained because Habitat
    # floor height varies across scenes.
    if not torch.allclose(
        extrinsics[:2, 3], robot_pose[:2], rtol=0.0, atol=1.0e-3
    ):
        raise ValueError(
            "camera_to_world translation is not bound to robot_pose at capture time"
        )
    if float(intrinsics[0, 0]) <= 0.0 or float(intrinsics[1, 1]) <= 0.0:
        raise ValueError("camera focal lengths must be positive")
    semantic_source = str(record["semantic_source"])
    if semantic_source not in SEMANTIC_SOURCES:
        raise ValueError(f"unsupported semantic source {semantic_source!r}")
    if semantic_source != "none":
        for name in (
            "encoder_checkpoint_sha256",
            "ontology_sha256",
            "mapping_sha256",
        ):
            _hash(f"frame {name}", record.get(name))
    normalized = dict(record)
    normalized["frame_id"] = str(record["frame_id"])
    normalized["robot_id"] = str(record["robot_id"])
    normalized["capture_time_s"] = capture
    normalized["server_arrival_time_s"] = arrival
    normalized["decision_time_s"] = decision
    normalized["intrinsics"] = intrinsics.to(torch.float32)
    normalized["camera_to_world"] = extrinsics.to(torch.float32)
    normalized["robot_pose"] = tuple(float(value) for value in robot_pose)
    normalized["server_pose"] = tuple(float(value) for value in server_pose)
    normalized["semantic_source"] = semantic_source
    return normalized


def _resize_channel_first(value: torch.Tensor, height: int, width: int, *, mode: str) -> torch.Tensor:
    if value.dim() == 2:
        value = value.unsqueeze(0)
    if value.dim() != 3:
        raise ValueError("visual field must be [C,H,W] or [H,W]")
    if value.shape[-2:] != (height, width):
        kwargs: Dict[str, Any] = {}
        if mode != "nearest":
            kwargs["align_corners"] = False
        value = F.interpolate(value.unsqueeze(0), size=(height, width), mode=mode, **kwargs).squeeze(0)
    return value


def _project_depth(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_world: torch.Tensor,
    *,
    origin_xy: Tuple[float, float],
    resolution_m: float,
    map_shape: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    depth = torch.as_tensor(depth, dtype=torch.float32).squeeze()
    if depth.dim() != 2:
        raise ValueError("depth must be [H,W]")
    height, width = depth.shape
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    valid = torch.isfinite(depth) & (depth > 0.0)
    z = depth[valid]
    if z.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty, empty.to(torch.float32), empty
    k = torch.as_tensor(intrinsics, dtype=torch.float32)
    x = (columns[valid] - k[0, 2]) * z / k[0, 0]
    y = (rows[valid] - k[1, 2]) * z / k[1, 1]
    points = torch.stack((x, y, z, torch.ones_like(z)), dim=0)
    world = torch.as_tensor(camera_to_world, dtype=torch.float32) @ points
    gx = torch.floor((world[0] - float(origin_xy[0])) / float(resolution_m)).to(torch.long)
    gy = torch.floor((world[1] - float(origin_xy[1])) / float(resolution_m)).to(torch.long)
    in_bounds = (gx >= 0) & (gx < map_shape[1]) & (gy >= 0) & (gy < map_shape[0])
    pixel_ids = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()[in_bounds]
    return gx[in_bounds], gy[in_bounds], world[2, in_bounds], pixel_ids


class TeamWorldBeliefFuser:
    """Fuse and cache exactly one team world belief for each snapshot id."""

    def __init__(
        self,
        *,
        feature_channels: int,
        semantic_channels: int,
        encoder: Optional[FrozenVisualEncoder] = None,
        allow_gt_g4_oracle: bool = False,
    ) -> None:
        self.feature_channels = int(feature_channels)
        self.semantic_channels = int(semantic_channels)
        if self.feature_channels <= 0 or self.semantic_channels <= 0:
            raise ValueError("feature/semantic channels must be positive")
        self.encoder = encoder
        if encoder is not None:
            encoder_features = int(getattr(encoder, "feature_channels", self.feature_channels))
            encoder_semantics = int(getattr(encoder, "semantic_channels", self.semantic_channels))
            if encoder_features != self.feature_channels:
                raise ValueError("fuser/encoder feature channel contracts differ")
            if encoder_semantics != self.semantic_channels:
                raise ValueError("fuser/encoder semantic channel contracts differ")
        self.allow_gt_g4_oracle = bool(allow_gt_g4_oracle)
        self._encoded_frame_cache: Dict[str, Mapping[str, torch.Tensor]] = {}
        self._snapshot_cache: Dict[str, Dict[str, Any]] = {}
        self._snapshot_request_sha256: Dict[str, str] = {}
        self.encoder_call_count = 0

    def _encoded(self, frame: Mapping[str, Any], provenance: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        frame_id = str(provenance["frame_id"])
        if frame_id in self._encoded_frame_cache:
            return self._encoded_frame_cache[frame_id]
        result: Mapping[str, torch.Tensor]
        if self.encoder is None:
            result = {}
        else:
            rgb = frame.get("rgb")
            if rgb is None:
                result = {}
            else:
                rgb_tensor = torch.as_tensor(rgb)
                if rgb_tensor.dim() == 3 and rgb_tensor.shape[-1] in (3, 4):
                    rgb_tensor = rgb_tensor[..., :3].permute(2, 0, 1)
                if rgb_tensor.dim() != 3 or int(rgb_tensor.shape[0]) != 3:
                    raise ValueError("rgb must have shape [H,W,3/4] or [3,H,W]")
                result = dict(self.encoder.encode(rgb_tensor))
                self.encoder_call_count += 1
        self._encoded_frame_cache[frame_id] = result
        return result

    def fuse_snapshot(
        self,
        *,
        snapshot_id: str,
        snapshot_time_s: float,
        hard_map: torch.Tensor,
        frames: Sequence[Mapping[str, Any]],
        map_resolution_m: float,
        map_origin_xy: Sequence[float],
        ontology_sha256: str,
        mapping_sha256: str,
    ) -> Dict[str, Any]:
        snapshot_id = str(snapshot_id)
        if not snapshot_id:
            raise ValueError("snapshot_id must not be empty")
        snapshot_time = _finite("snapshot_time_s", snapshot_time_s)
        resolution = float(map_resolution_m)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("map_resolution_m must be finite and positive")
        origin = tuple(float(v) for v in map_origin_xy)
        if len(origin) != 2 or not all(math.isfinite(v) for v in origin):
            raise ValueError("map_origin_xy must contain two finite values")
        hard = torch.as_tensor(hard_map).detach().cpu()
        if hard.dim() != 2:
            raise ValueError("hard_map must be a 2-D occupancy grid")
        map_shape = (int(hard.shape[0]), int(hard.shape[1]))
        ontology_hash = _hash("ontology_sha256", ontology_sha256)
        mapping_hash = _hash("mapping_sha256", mapping_sha256)
        request_sha256 = _sha256_json(
            _content_signature(
                {
                    "snapshot_id": snapshot_id,
                    "snapshot_time_s": snapshot_time,
                    "hard_map": hard,
                    "frames": list(frames),
                    "map_resolution_m": resolution,
                    "map_origin_xy": origin,
                    "ontology_sha256": ontology_hash,
                    "mapping_sha256": mapping_hash,
                }
            )
        )
        if snapshot_id in self._snapshot_cache:
            if self._snapshot_request_sha256.get(snapshot_id) != request_sha256:
                raise ValueError(
                    "snapshot_id collision: cached belief inputs changed"
                )
            return self._snapshot_cache[snapshot_id]

        depth_sum = torch.zeros(map_shape)
        depth_weight = torch.zeros(map_shape)
        height_sum = torch.zeros(map_shape)
        feature_sum = torch.zeros((self.feature_channels, *map_shape))
        feature_weight = torch.zeros(map_shape)
        semantic_sum = torch.zeros((self.semantic_channels, *map_shape))
        semantic_weight = torch.zeros(map_shape)
        semantic_entropy_sum = torch.zeros(map_shape)
        view_count = torch.zeros(map_shape)
        most_recent_capture = torch.full(map_shape, float("-inf"))
        provenance_records = []
        seen_frame_ids = set()
        semantic_sources = set()

        for raw_frame in frames:
            if not isinstance(raw_frame, Mapping) or not isinstance(raw_frame.get("provenance"), Mapping):
                raise ValueError("each visual frame needs a provenance mapping")
            provenance = _validate_frame_provenance(
                raw_frame["provenance"], snapshot_time_s=snapshot_time
            )
            frame_id = provenance["frame_id"]
            if frame_id in seen_frame_ids:
                raise ValueError(f"duplicate visual frame id {frame_id!r}")
            seen_frame_ids.add(frame_id)
            source = provenance["semantic_source"]
            if source == "habitat_gt_g4_oracle" and not self.allow_gt_g4_oracle:
                raise ValueError("Habitat GT semantic is restricted to the G4 oracle arm")
            if source != "none":
                semantic_sources.add(source)
                if _hash("frame ontology_sha256", provenance.get("ontology_sha256")) != ontology_hash:
                    raise ValueError("frame and world-belief ontology hashes differ")
                if _hash("frame mapping_sha256", provenance.get("mapping_sha256")) != mapping_hash:
                    raise ValueError("frame and world-belief mapping hashes differ")
            encoded = self._encoded(raw_frame, provenance)
            depth_value = raw_frame.get("depth")
            if depth_value is None:
                provenance_records.append(provenance)
                continue
            depth = torch.as_tensor(depth_value, dtype=torch.float32).squeeze()
            if depth.dim() != 2:
                raise ValueError("depth must be [H,W]")
            image_height, image_width = map(int, depth.shape)
            gx, gy, projected_height, pixel_ids = _project_depth(
                depth,
                provenance["intrinsics"],
                provenance["camera_to_world"],
                origin_xy=origin,
                resolution_m=resolution,
                map_shape=map_shape,
            )
            if gx.numel() == 0:
                provenance_records.append(provenance)
                continue
            if _os_vis.environ.get("VISUAL_FLOOR_REREF") == "1":
                # asym/vis_v1 fix (default off): the rendered floor sits ~0.13 m
                # below the calibration ground; re-reference heights to the floor
                # seen in this frame (median height of points on observed-free
                # cells below 0.3 m), as in the blind-spot SegFormer cache.
                on_free = hard[gy, gx] == 0
                low = on_free & (projected_height < 0.3) & (projected_height > -0.6)
                if int(low.sum()) >= 200:
                    projected_height = projected_height - projected_height[low].median()
            flat_ids = gy * map_shape[1] + gx
            depth_flat = depth.reshape(-1)[pixel_ids]
            confidence = (1.0 / (1.0 + depth_flat)).clamp(0.0, 1.0)
            depth_sum.view(-1).scatter_add_(0, flat_ids, depth_flat * confidence)
            depth_weight.view(-1).scatter_add_(0, flat_ids, confidence)
            height_sum.view(-1).scatter_add_(0, flat_ids, projected_height * confidence)
            view_count.view(-1).scatter_add_(0, flat_ids, torch.ones_like(confidence))
            captures = torch.full_like(confidence, float(provenance["capture_time_s"]))
            # ``scatter_reduce_`` is available in the supported PyTorch range.
            most_recent_capture.view(-1).scatter_reduce_(
                0, flat_ids, captures, reduce="amax", include_self=True
            )

            feature_value = raw_frame.get("feature", encoded.get("feature"))
            if feature_value is not None:
                feature = _resize_channel_first(
                    torch.as_tensor(feature_value, dtype=torch.float32),
                    image_height,
                    image_width,
                    mode="bilinear",
                )
                if int(feature.shape[0]) != self.feature_channels:
                    raise ValueError("feature channel count does not match the frozen contract")
                feature_pixels = feature.reshape(self.feature_channels, -1)[:, pixel_ids]
                feature_sum.view(self.feature_channels, -1).scatter_add_(
                    1, flat_ids.unsqueeze(0).expand(self.feature_channels, -1),
                    feature_pixels * confidence.unsqueeze(0),
                )
                feature_weight.view(-1).scatter_add_(0, flat_ids, confidence)

            semantic_value = raw_frame.get("semantic_probability", encoded.get("semantic_probability"))
            if semantic_value is not None:
                if source == "none":
                    raise ValueError("semantic probability requires explicit provenance")
                semantic = _resize_channel_first(
                    torch.as_tensor(semantic_value, dtype=torch.float32),
                    image_height,
                    image_width,
                    mode="bilinear",
                )
                if int(semantic.shape[0]) != self.semantic_channels:
                    raise ValueError("semantic channel count does not match the ontology")
                semantic = semantic.clamp_min(0.0)
                semantic = semantic / semantic.sum(dim=0, keepdim=True).clamp_min(1.0e-8)
                entropy = -(semantic.clamp_min(1.0e-8).log() * semantic).sum(dim=0)
                entropy = entropy / max(math.log(self.semantic_channels), 1.0)
                semantic_confidence = (1.0 - entropy.reshape(-1)[pixel_ids]).clamp(0.0, 1.0)
                semantic_pixels = semantic.reshape(self.semantic_channels, -1)[:, pixel_ids]
                semantic_sum.view(self.semantic_channels, -1).scatter_add_(
                    1,
                    flat_ids.unsqueeze(0).expand(self.semantic_channels, -1),
                    semantic_pixels * semantic_confidence.unsqueeze(0),
                )
                semantic_weight.view(-1).scatter_add_(0, flat_ids, semantic_confidence)
                semantic_entropy_sum.view(-1).scatter_add_(
                    0, flat_ids, entropy.reshape(-1)[pixel_ids] * semantic_confidence
                )
            provenance_records.append(provenance)

        if len(semantic_sources) > 1:
            raise ValueError("one world-belief snapshot cannot mix semantic sources")

        depth_available = depth_weight > 0.0
        rgb_available = feature_weight > 0.0
        semantic_available = semantic_weight > 0.0
        depth_mean = depth_sum / depth_weight.clamp_min(1.0e-8)
        height_mean = height_sum / depth_weight.clamp_min(1.0e-8)
        feature_mean = feature_sum / feature_weight.clamp_min(1.0e-8).unsqueeze(0)
        semantic_mean = semantic_sum / semantic_weight.clamp_min(1.0e-8).unsqueeze(0)
        semantic_entropy = semantic_entropy_sum / semantic_weight.clamp_min(1.0e-8)
        age = torch.where(
            torch.isfinite(most_recent_capture),
            torch.full_like(most_recent_capture, snapshot_time) - most_recent_capture,
            torch.zeros_like(most_recent_capture),
        ).clamp_min(0.0)

        encoder_hash = ""
        segformer_mapping_hash = ""
        feature_bottleneck_hash = _sha256_json(
            {
                "schema": "external_frozen_visual_feature.v1",
                "output_channels": self.feature_channels,
            }
        )
        if self.encoder is not None:
            encoder_hash = _hash("encoder checkpoint_sha256", self.encoder.checkpoint_sha256)
            segformer_mapping_hash = _hash(
                "encoder segformer_mapping_sha256",
                getattr(
                    self.encoder,
                    "segformer_mapping_sha256",
                    self.encoder.mapping_sha256,
                ),
            )
            feature_bottleneck_hash = _hash(
                "encoder feature_bottleneck_sha256",
                getattr(self.encoder, "feature_bottleneck_sha256", feature_bottleneck_hash),
            )
            if _hash("encoder ontology_sha256", self.encoder.ontology_sha256) != ontology_hash:
                raise ValueError("encoder/world-belief ontology hashes differ")
            uses_gt_g4_oracle = semantic_sources == {"habitat_gt_g4_oracle"}
            if (
                _hash("encoder mapping_sha256", self.encoder.mapping_sha256)
                != mapping_hash
                and not (self.allow_gt_g4_oracle and uses_gt_g4_oracle)
            ):
                raise ValueError("encoder/world-belief mapping hashes differ")
        belief = {
            "schema": WORLD_BELIEF_SCHEMA,
            "input_source": WORLD_BELIEF_INPUT_SOURCE,
            "snapshot_id": snapshot_id,
            "snapshot_time_s": snapshot_time,
            "map_resolution_m": resolution,
            "map_origin_xy": origin,
            "map_shape": map_shape,
            "hard_map_sha256": hashlib.sha256(hard.numpy().tobytes()).hexdigest(),
            "ontology_sha256": ontology_hash,
            "mapping_sha256": mapping_hash,
            "segformer_mapping_sha256": segformer_mapping_hash,
            "encoder_checkpoint_sha256": encoder_hash,
            "feature_bottleneck_sha256": feature_bottleneck_hash,
            "feature_channels": self.feature_channels,
            "semantic_channels": self.semantic_channels,
            "frame_provenance": provenance_records,
            "frame_ids": [record["frame_id"] for record in provenance_records],
            "belief": {
                "observed_occupancy": hard.clone(),
                "depth": depth_mean,
                "height": height_mean,
                "visual_feature": feature_mean,
                "semantic_probability": semantic_mean,
                "semantic_entropy": semantic_entropy,
                "view_count": view_count,
                "age": age,
                "A_depth": depth_available.to(torch.float32),
                "A_rgb": rgb_available.to(torch.float32),
                "A_sem": semantic_available.to(torch.float32),
                "C_depth": (depth_weight / view_count.clamp_min(1.0)).clamp(0.0, 1.0),
                "C_feat": (feature_weight / view_count.clamp_min(1.0)).clamp(0.0, 1.0),
                "C_sem": (semantic_weight / view_count.clamp_min(1.0)).clamp(0.0, 1.0),
            },
            "completed_map_present": False,
        }
        belief["protocol_sha256"] = _sha256_json(_protocol_payload(belief))
        self._snapshot_cache[snapshot_id] = belief
        self._snapshot_request_sha256[snapshot_id] = request_sha256
        return belief


def validate_world_belief_snapshot(
    snapshot: Mapping[str, Any],
    *,
    include_semantic: bool = True,
    expected_encoder_checkpoint_sha256: Optional[str] = None,
    expected_ontology_sha256: Optional[str] = None,
    expected_mapping_sha256: Optional[str] = None,
    expected_segformer_mapping_sha256: Optional[str] = None,
    expected_feature_bottleneck_sha256: Optional[str] = None,
) -> None:
    if snapshot.get("schema") != WORLD_BELIEF_SCHEMA:
        raise ValueError("unsupported world-belief schema")
    if snapshot.get("input_source") != WORLD_BELIEF_INPUT_SOURCE:
        raise ValueError("world belief is not a decision-time input")
    if bool(snapshot.get("completed_map_present", True)):
        raise ValueError("predicted completion must never be stored as observed world belief")
    map_shape = tuple(int(v) for v in snapshot.get("map_shape", ()))
    if len(map_shape) != 2 or min(map_shape) <= 0:
        raise ValueError("invalid world-belief map shape")
    snapshot_id = str(snapshot.get("snapshot_id", ""))
    if not snapshot_id:
        raise ValueError("world belief snapshot_id is missing")
    resolution = _finite("map_resolution_m", snapshot.get("map_resolution_m"))
    if resolution <= 0.0:
        raise ValueError("map_resolution_m must be positive")
    origin = tuple(float(value) for value in snapshot.get("map_origin_xy", ()))
    if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
        raise ValueError("map_origin_xy must contain two finite values")
    belief = snapshot.get("belief")
    if not isinstance(belief, Mapping):
        raise ValueError("world belief payload is missing")
    required = {
        "observed_occupancy", "depth", "height", "visual_feature",
        "view_count", "age", "A_depth", "A_rgb", "C_depth", "C_feat",
    }
    if include_semantic:
        required.update(
            {
                "semantic_probability", "semantic_entropy", "A_sem", "C_sem",
            }
        )
    missing = sorted(required - set(belief))
    if missing:
        raise KeyError(f"world belief missing {missing}")
    for name in required:
        value = torch.as_tensor(belief[name])
        if value.shape[-2:] != map_shape or not bool(torch.isfinite(value.to(torch.float32)).all()):
            raise ValueError(f"world belief {name} is invalid")
    feature_channels = int(snapshot.get("feature_channels", 0))
    semantic_channels = int(snapshot.get("semantic_channels", 0))
    if feature_channels <= 0 or (include_semantic and semantic_channels <= 0):
        raise ValueError("world belief channel contract is missing")
    if tuple(torch.as_tensor(belief["visual_feature"]).shape) != (
        feature_channels, *map_shape
    ):
        raise ValueError("world belief feature width does not match provenance")
    if include_semantic:
        if tuple(torch.as_tensor(belief["semantic_probability"]).shape) != (
            semantic_channels, *map_shape
        ):
            raise ValueError("world belief semantic width does not match provenance")
    top_hashes = {
        "hard_map_sha256": _hash(
            "hard_map_sha256", snapshot.get("hard_map_sha256")
        ),
        "ontology_sha256": _hash(
            "ontology_sha256", snapshot.get("ontology_sha256")
        ),
        "mapping_sha256": _hash(
            "mapping_sha256", snapshot.get("mapping_sha256")
        ),
        "segformer_mapping_sha256": _hash(
            "segformer_mapping_sha256",
            snapshot.get("segformer_mapping_sha256"),
            required=False,
        ),
        "encoder_checkpoint_sha256": _hash(
            "encoder_checkpoint_sha256",
            snapshot.get("encoder_checkpoint_sha256"),
            required=False,
        ),
        "feature_bottleneck_sha256": _hash(
            "feature_bottleneck_sha256",
            snapshot.get("feature_bottleneck_sha256"),
        ),
    }
    hard = torch.as_tensor(belief["observed_occupancy"]).detach().cpu().contiguous()
    hard_sha256 = hashlib.sha256(hard.view(torch.uint8).numpy().tobytes()).hexdigest()
    if hard_sha256 != top_hashes["hard_map_sha256"]:
        raise ValueError("world belief hard-map hash does not match observed occupancy")
    mask_names = ["A_depth", "A_rgb", "C_depth", "C_feat"]
    if include_semantic:
        mask_names.extend(("A_sem", "C_sem"))
    for name in mask_names:
        value = torch.as_tensor(belief[name])
        if bool((value < 0).any()) or bool((value > 1).any()):
            raise ValueError(f"world belief {name} must be in [0,1]")
    frame_ids = list(snapshot.get("frame_ids", []))
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("world belief contains duplicate frame ids")
    if len(frame_ids) != len(snapshot.get("frame_provenance", [])):
        raise ValueError("world belief frame reference/provenance count mismatch")
    snapshot_time = _finite("snapshot_time_s", snapshot.get("snapshot_time_s"))
    records = []
    semantic_sources = set()
    for record in snapshot.get("frame_provenance", []):
        normalized = _validate_frame_provenance(
            record, snapshot_time_s=snapshot_time
        )
        records.append(normalized)
        source = normalized["semantic_source"]
        if source != "none":
            semantic_sources.add(source)
            if _hash(
                "frame ontology_sha256", normalized.get("ontology_sha256")
            ) != top_hashes["ontology_sha256"]:
                raise ValueError("frame/world-belief ontology hash mismatch")
            if _hash(
                "frame mapping_sha256", normalized.get("mapping_sha256")
            ) != top_hashes["mapping_sha256"]:
                raise ValueError("frame/world-belief mapping hash mismatch")
            if _hash(
                "frame encoder_checkpoint_sha256",
                normalized.get("encoder_checkpoint_sha256"),
            ) != top_hashes["encoder_checkpoint_sha256"]:
                raise ValueError("frame/world-belief encoder hash mismatch")
    if len(semantic_sources) > 1:
        raise ValueError("world belief mixes semantic sources")
    if semantic_sources == {"segformer"}:
        if not top_hashes["segformer_mapping_sha256"]:
            raise ValueError("SegFormer world belief lacks its mapping hash")
        if not top_hashes["encoder_checkpoint_sha256"]:
            raise ValueError("SegFormer world belief lacks its checkpoint hash")
    expected_hashes = {
        "encoder_checkpoint_sha256": expected_encoder_checkpoint_sha256,
        "ontology_sha256": expected_ontology_sha256,
        "mapping_sha256": expected_mapping_sha256,
        "segformer_mapping_sha256": expected_segformer_mapping_sha256,
        "feature_bottleneck_sha256": expected_feature_bottleneck_sha256,
    }
    for name, expected in expected_hashes.items():
        if expected is not None and top_hashes[name] != _hash(
            f"expected {name}", expected
        ):
            raise ValueError(f"world belief {name} differs from frozen runtime")
    protocol_sha256 = _hash(
        "protocol_sha256", snapshot.get("protocol_sha256")
    )
    try:
        computed_protocol_sha256 = _sha256_json(_protocol_payload(snapshot))
    except KeyError as exc:
        raise KeyError(f"world belief protocol field is missing: {exc.args[0]}") from exc
    if protocol_sha256 != computed_protocol_sha256:
        raise ValueError("world belief protocol hash is not reproducible")


def _crop_pool(value: torch.Tensor, origin_xy: Tuple[int, int], patch_size: int, pooling_scale: int, *, maximum: bool = False) -> torch.Tensor:
    value = torch.as_tensor(value)
    if value.dim() == 2:
        value = value.unsqueeze(0)
    channels, height, width = value.shape
    span = int(patch_size) * int(pooling_scale)
    crop = torch.zeros((channels, span, span), dtype=value.dtype, device=value.device)
    x0, y0 = map(int, origin_xy)
    src_x0, src_y0 = max(x0, 0), max(y0, 0)
    src_x1, src_y1 = min(x0 + span, width), min(y0 + span, height)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
        crop[:, dst_y0:dst_y0 + src_y1 - src_y0, dst_x0:dst_x0 + src_x1 - src_x0] = value[:, src_y0:src_y1, src_x0:src_x1]
    blocks = crop.reshape(channels, patch_size, pooling_scale, patch_size, pooling_scale)
    if maximum:
        return blocks.amax(dim=(2, 4))
    return blocks.to(torch.float32).mean(dim=(2, 4))


def lazy_crop_pair_patches(
    snapshot: Mapping[str, Any],
    anchors_grid: torch.Tensor,
    *,
    patch_size: int,
    patch_resolution_m: float,
    path_tube_mask: Optional[torch.Tensor] = None,
    include_visual: bool = True,
    include_semantic: bool = True,
    include_semantic_evidence_statistics: bool = False,
) -> Dict[str, torch.Tensor]:
    """Crop anchor/path-tube patches without duplicating snapshot storage."""

    include_semantic = bool(include_visual and include_semantic)
    if include_visual:
        validate_world_belief_snapshot(
            snapshot,
            include_semantic=include_semantic,
        )
    else:
        if snapshot.get("schema") != WORLD_BELIEF_SCHEMA:
            raise ValueError("unsupported world-belief schema")
        if snapshot.get("input_source") != WORLD_BELIEF_INPUT_SOURCE:
            raise ValueError("world belief is not a decision-time input")
        if bool(snapshot.get("completed_map_present", True)):
            raise ValueError("predicted completion must never be used as observed geometry")
        belief_value = snapshot.get("belief")
        if not isinstance(belief_value, Mapping) or "observed_occupancy" not in belief_value:
            raise ValueError("observed occupancy is missing from geometry belief")
    anchors = torch.as_tensor(anchors_grid, dtype=torch.long)
    if anchors.dim() != 3 or int(anchors.shape[-1]) != 2:
        raise ValueError("anchors_grid must have shape [N,M,2]")
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    native_resolution = float(snapshot["map_resolution_m"])
    requested_resolution = float(patch_resolution_m)
    if requested_resolution < native_resolution or not math.isfinite(requested_resolution):
        raise ValueError("patch resolution must be finite and no finer than the world belief")
    pooling_scale = max(1, int(round(requested_resolution / native_resolution)))
    belief = snapshot["belief"]
    hard = torch.as_tensor(belief["observed_occupancy"])
    semantic_probability_native = None
    semantic_support_native = None
    if include_semantic and include_semantic_evidence_statistics:
        semantic_support_native = (
            torch.as_tensor(belief["A_sem"], dtype=torch.float32)
            * torch.as_tensor(belief["C_sem"], dtype=torch.float32)
        ).clamp(0.0, 1.0)
        semantic_probability_native = torch.as_tensor(
            belief["semantic_probability"], dtype=torch.float32
        )
    map_origin_x, map_origin_y = (float(v) for v in snapshot["map_origin_xy"])
    known_free = (hard == 0).to(torch.float32)
    known_occupied = (hard > 0).to(torch.float32)
    unknown = (hard < 0).to(torch.float32)
    n, m = map(int, anchors.shape[:2])
    if path_tube_mask is None:
        tubes = torch.zeros((n, m, *hard.shape), dtype=torch.float32)
    else:
        tubes = torch.as_tensor(path_tube_mask, dtype=torch.float32)
        if tuple(tubes.shape) != (n, m, *hard.shape):
            raise ValueError("path_tube_mask must be [N,M,map_H,map_W]")
        if bool((tubes < 0).any()) or bool((tubes > 1).any()):
            raise ValueError("path_tube_mask must be in [0,1]")

    output_names = [
        "geometry_patch", "unknown_mask", "relevance_mask", "world_to_patch",
        "patch_valid_mask",
    ]
    if include_visual:
        output_names.extend(
            [
                "depth_patch", "feature_patch", "depth_availability",
                "rgb_availability", "depth_confidence", "feature_confidence",
            ]
        )
    if include_semantic:
        output_names.extend(
            [
                "semantic_patch", "semantic_availability",
                "semantic_confidence",
            ]
        )
        if include_semantic_evidence_statistics:
            output_names.extend(
                ("semantic_evidence_numerator", "semantic_support_mean")
            )
    outputs: MutableMapping[str, list] = {name: [] for name in output_names}
    for robot_index in range(n):
        row: MutableMapping[str, list] = {key: [] for key in outputs}
        for frontier_index in range(m):
            anchor_x, anchor_y = (int(v) for v in anchors[robot_index, frontier_index])
            anchor_valid = bool(
                0 <= anchor_x < int(hard.shape[1])
                and 0 <= anchor_y < int(hard.shape[0])
            )
            half_span = (patch_size // 2) * pooling_scale
            bin_half = pooling_scale // 2
            origin = (anchor_x - half_span - bin_half, anchor_y - half_span - bin_half)
            path_patch = _crop_pool(
                tubes[robot_index, frontier_index], origin, patch_size, pooling_scale, maximum=True
            )
            hard_geometry = (
                _crop_pool(known_free, origin, patch_size, pooling_scale),
                _crop_pool(known_occupied, origin, patch_size, pooling_scale),
                _crop_pool(unknown, origin, patch_size, pooling_scale),
            )
            camera_geometry = (
                (
                    _crop_pool(belief["height"], origin, patch_size, pooling_scale),
                    _crop_pool(belief["view_count"], origin, patch_size, pooling_scale),
                    _crop_pool(belief["age"], origin, patch_size, pooling_scale),
                )
                if include_visual
                else tuple(torch.zeros_like(hard_geometry[0]) for _ in range(3))
            )
            geometry = torch.cat(hard_geometry + camera_geometry + (path_patch,), dim=0)
            relevance = torch.maximum(path_patch, geometry[2:3])
            transform = torch.tensor(
                [
                    [
                        1.0 / (native_resolution * pooling_scale),
                        0.0,
                        -map_origin_x / (native_resolution * pooling_scale)
                        - origin[0] / pooling_scale,
                    ],
                    [
                        0.0,
                        1.0 / (native_resolution * pooling_scale),
                        -map_origin_y / (native_resolution * pooling_scale)
                        - origin[1] / pooling_scale,
                    ],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
            )
            values = {
                "geometry_patch": geometry,
                "unknown_mask": geometry[2:3],
                "relevance_mask": relevance,
                "world_to_patch": transform,
                "patch_valid_mask": torch.tensor(
                    [float(anchor_valid)], dtype=torch.float32
                ),
            }
            if include_visual:
                values.update(
                    {
                        "depth_patch": torch.cat(
                            (
                                _crop_pool(belief["depth"], origin, patch_size, pooling_scale),
                                _crop_pool(belief["height"], origin, patch_size, pooling_scale),
                            ),
                            dim=0,
                        ),
                        "feature_patch": _crop_pool(
                            belief["visual_feature"], origin, patch_size, pooling_scale
                        ),
                        "depth_availability": _crop_pool(belief["A_depth"], origin, patch_size, pooling_scale, maximum=True),
                        "rgb_availability": _crop_pool(belief["A_rgb"], origin, patch_size, pooling_scale, maximum=True),
                        "depth_confidence": _crop_pool(belief["C_depth"], origin, patch_size, pooling_scale),
                        "feature_confidence": _crop_pool(belief["C_feat"], origin, patch_size, pooling_scale),
                    }
                )
            if include_semantic:
                values.update(
                    {
                        "semantic_patch": torch.cat(
                            (
                                _crop_pool(belief["semantic_probability"], origin, patch_size, pooling_scale),
                                _crop_pool(belief["semantic_entropy"], origin, patch_size, pooling_scale),
                            ),
                            dim=0,
                        ),
                        "semantic_availability": _crop_pool(
                            belief["A_sem"], origin, patch_size, pooling_scale,
                            maximum=True,
                        ),
                        "semantic_confidence": _crop_pool(
                            belief["C_sem"], origin, patch_size, pooling_scale
                        ),
                    }
                )
                if include_semantic_evidence_statistics:
                    assert semantic_support_native is not None
                    assert semantic_probability_native is not None
                    values.update(
                        {
                            # Multiply at native map resolution before pooling.
                            # Pooling P, A and C independently and multiplying
                            # the pooled tensors attenuates sparse evidence twice.
                            "semantic_evidence_numerator": _crop_pool(
                                semantic_probability_native
                                * semantic_support_native.unsqueeze(0),
                                origin,
                                patch_size,
                                pooling_scale,
                            ),
                            "semantic_support_mean": _crop_pool(
                                semantic_support_native,
                                origin,
                                patch_size,
                                pooling_scale,
                            ),
                        }
                    )
            if not anchor_valid:
                # (-1,-1) is the collector's missing-patch sentinel.  Never
                # reinterpret it as a real crop near the map's top-left; that
                # leaked unrelated geometry and semantic tokens into otherwise
                # valid candidate rows.
                for key, value in tuple(values.items()):
                    if key != "patch_valid_mask":
                        values[key] = torch.zeros_like(value)
            for key, value in values.items():
                row[key].append(value)
        for key in outputs:
            outputs[key].append(torch.stack(row[key], dim=0))
    result = {key: torch.stack(value, dim=0) for key, value in outputs.items()}
    result["cell_area_m2"] = torch.tensor(
        (native_resolution * pooling_scale) ** 2, dtype=torch.float32
    )
    return dict(result)


def build_spatial_completion_targets_from_maps(
    *,
    hard_map: torch.Tensor,
    hidden_ground_truth_map: torch.Tensor,
    anchors_grid: torch.Tensor,
    start_grids: torch.Tensor,
    target_grids: torch.Tensor,
    belief_path_length_m: torch.Tensor,
    ground_truth_path_length_m: torch.Tensor,
    reachability_measured_mask: torch.Tensor,
    native_resolution_m: float,
    patch_size: int,
    patch_resolution_m: float,
    hidden_binary_threshold: float = 0.5,
    discovery_opened_count: Optional[torch.Tensor] = None,
    planner_name: str = "fast_astar_on_grid",
    footprint_radius_m: float = 0.0,
    horizon_m: Optional[float] = None,
    hidden_semantic_ground_truth_map: Optional[torch.Tensor] = None,
    hidden_semantic_class_indices: Optional[Sequence[int]] = None,
    semantic_ontology_sha256: Optional[str] = None,
    semantic_label_source: Optional[str] = None,
    semantic_ignore_index: int = -1,
) -> Dict[str, Any]:
    """Build strict hidden occupancy/reachability/detour/semantic labels.

    Hidden truth is consumed only here and is returned under the label payload;
    it never enters :class:`TeamWorldBeliefFuser` or pair input crops.
    Passing an ontology-index grid enables the v2 label-only hidden semantic
    oracle. Structural classes can be excluded with ``class_indices`` so the
    new head is supervised on openings and room/object affordances instead of
    relearning wall/floor/ceiling geometry.
    """

    from graph_scorer.training.spatial_completion_losses import (
        SPATIAL_TARGET_SCHEMA,
        SPATIAL_TARGET_SCHEMA_V2,
    )

    hard = torch.as_tensor(hard_map).detach().cpu()
    ground_truth = torch.as_tensor(hidden_ground_truth_map).detach().cpu()
    anchors = torch.as_tensor(anchors_grid, dtype=torch.long).detach().cpu()
    starts = torch.as_tensor(start_grids, dtype=torch.long).detach().cpu()
    targets = torch.as_tensor(target_grids, dtype=torch.long).detach().cpu()
    if hard.dim() != 2 or ground_truth.shape != hard.shape:
        raise ValueError("hard and hidden ground-truth maps must be aligned 2-D grids")
    if anchors.dim() != 3 or int(anchors.shape[-1]) != 2:
        raise ValueError("anchors_grid must be [N,M,2]")
    n, m = map(int, anchors.shape[:2])
    if tuple(starts.shape) != (n, 2) or tuple(targets.shape) != (m, 2):
        raise ValueError("start_grids/target_grids must be [N,2]/[M,2]")
    belief_length = torch.as_tensor(belief_path_length_m, dtype=torch.float64)
    truth_length = torch.as_tensor(ground_truth_path_length_m, dtype=torch.float64)
    measured = torch.as_tensor(reachability_measured_mask)
    if belief_length.shape != (n, m) or truth_length.shape != (n, m):
        raise ValueError("path-length panels must be [N,M]")
    if measured.shape != (n, m) or measured.dtype != torch.bool:
        raise ValueError("reachability_measured_mask must be bool [N,M]")
    native_resolution = float(native_resolution_m)
    requested_resolution = float(patch_resolution_m)
    if native_resolution <= 0.0 or requested_resolution < native_resolution:
        raise ValueError("invalid native/patch resolution")
    pooling_scale = max(1, int(round(requested_resolution / native_resolution)))
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    threshold = float(hidden_binary_threshold)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("hidden_binary_threshold must be in [0,1]")

    semantic_ground_truth: Optional[torch.Tensor] = None
    semantic_indices: Tuple[int, ...] = ()
    if hidden_semantic_ground_truth_map is not None:
        semantic_raw = torch.as_tensor(hidden_semantic_ground_truth_map).detach().cpu()
        if semantic_raw.shape != hard.shape or semantic_raw.dim() != 2:
            raise ValueError(
                "hidden semantic ground-truth map must align with occupancy map"
            )
        if semantic_raw.dtype.is_floating_point:
            if (
                not bool(torch.isfinite(semantic_raw).all())
                or not bool(torch.equal(semantic_raw, semantic_raw.round()))
            ):
                raise ValueError("hidden semantic ground truth must contain integer IDs")
        semantic_ground_truth = semantic_raw.to(torch.long)
        if hidden_semantic_class_indices is None:
            raise ValueError(
                "hidden semantic oracle requires explicit non-structural class indices"
            )
        semantic_indices = tuple(
            int(value) for value in hidden_semantic_class_indices
        )
        if (
            len(semantic_indices) <= 1
            or len(set(semantic_indices)) != len(semantic_indices)
            or min(semantic_indices) < 0
            or int(semantic_ignore_index) in semantic_indices
        ):
            raise ValueError(
                "hidden semantic class indices must contain at least two unique valid IDs"
            )
        if len(str(semantic_ontology_sha256 or "")) != 64:
            raise ValueError("hidden semantic oracle requires an ontology SHA-256")
        if not str(semantic_label_source or "").strip():
            raise ValueError("hidden semantic oracle requires a label source")
    elif any(
        value is not None
        for value in (
            hidden_semantic_class_indices,
            semantic_ontology_sha256,
            semantic_label_source,
        )
    ):
        raise ValueError(
            "semantic label metadata cannot be supplied without a semantic oracle map"
        )

    occupied_count = torch.zeros((n, m, patch_size, patch_size), dtype=torch.float64)
    hidden_count = torch.zeros_like(occupied_count)
    map_height, map_width = map(int, hard.shape)
    anchor_valid = (
        (anchors[..., 0] >= 0)
        & (anchors[..., 0] < map_width)
        & (anchors[..., 1] >= 0)
        & (anchors[..., 1] < map_height)
    )
    semantic_count = (
        torch.zeros(
            (n, m, len(semantic_indices), patch_size, patch_size),
            dtype=torch.float64,
        )
        if semantic_ground_truth is not None
        else None
    )
    for robot_index in range(n):
        for frontier_index in range(m):
            if not bool(anchor_valid[robot_index, frontier_index]):
                # (-1,-1) is the collector's no-candidate sentinel.  Cropping
                # it as a real top-left patch creates unrelated Occupancy
                # labels and previously polluted fixed-val metrics.
                continue
            anchor_x, anchor_y = (int(v) for v in anchors[robot_index, frontier_index])
            half_span = (patch_size // 2) * pooling_scale
            bin_half = pooling_scale // 2
            origin = (anchor_x - half_span - bin_half, anchor_y - half_span - bin_half)
            hidden = hard < 0
            hidden_occupied = hidden & (ground_truth > 0)
            hidden_fraction = _crop_pool(
                hidden.to(torch.float64), origin, patch_size, pooling_scale
            )[0]
            occupied_fraction = _crop_pool(
                hidden_occupied.to(torch.float64), origin, patch_size, pooling_scale
            )[0]
            capacity = float(pooling_scale * pooling_scale)
            hidden_count[robot_index, frontier_index] = torch.round(
                hidden_fraction * capacity
            )
            occupied_count[robot_index, frontier_index] = torch.round(
                occupied_fraction * capacity
            )
            if semantic_count is not None and semantic_ground_truth is not None:
                for class_position, class_index in enumerate(semantic_indices):
                    semantic_fraction = _crop_pool(
                        (
                            hidden
                            & (semantic_ground_truth == int(class_index))
                        ).to(torch.float64),
                        origin,
                        patch_size,
                        pooling_scale,
                    )[0]
                    semantic_count[
                        robot_index, frontier_index, class_position
                    ] = torch.round(semantic_fraction * capacity)
    occupancy_target = torch.where(
        hidden_count > 0,
        occupied_count / hidden_count.clamp_min(1.0),
        torch.zeros_like(hidden_count),
    )
    hidden_mask = hidden_count > 0
    observed_mask = ~hidden_mask

    truth_finite = torch.isfinite(truth_length)
    belief_finite = torch.isfinite(belief_length)
    reachability_target = truth_finite.to(torch.float64)
    detour_measured = measured & truth_finite & belief_finite
    detour_censored = measured & ~truth_finite
    detour_target = torch.zeros((n, m), dtype=torch.float64)
    detour_target[detour_measured] = torch.clamp(
        truth_length[detour_measured] - belief_length[detour_measured], min=0.0
    )
    if discovery_opened_count is None:
        opened = torch.zeros_like(hidden_count)
    else:
        opened = torch.as_tensor(discovery_opened_count, dtype=torch.float64)
        if opened.shape != hidden_count.shape:
            raise ValueError("discovery_opened_count must align with hidden bins")

    horizon = None if horizon_m is None else float(horizon_m)
    if horizon is not None and (not math.isfinite(horizon) or horizon <= 0.0):
        raise ValueError("horizon_m must be finite and positive")
    label_provenance = {
        "input_used_for_labels_only": True,
        "hidden_ground_truth_used_as_student_input": False,
        "same_start_grid_sha256": hashlib.sha256(starts.numpy().tobytes()).hexdigest(),
        "same_target_grid_sha256": hashlib.sha256(targets.numpy().tobytes()).hexdigest(),
        "planner": str(planner_name),
        "footprint_radius_m": float(footprint_radius_m),
        "horizon_m": horizon,
        "native_resolution_m": native_resolution,
        "patch_resolution_m": requested_resolution,
        "pooling_scale": pooling_scale,
        "detour_definition": "max(gt_same_start_path-belief_same_start_path,0)",
        "unreachable_separated_by_measured_and_censored_masks": True,
        "invalid_patch_anchors_excluded_from_spatial_supervision": True,
        "invalid_patch_anchor_count": int((~anchor_valid).sum().item()),
    }
    if semantic_count is not None:
        label_provenance.update(
            {
                "hidden_semantic_ground_truth_used_as_student_input": False,
                "semantic_label_source": str(semantic_label_source),
                "semantic_ignore_index": int(semantic_ignore_index),
                "semantic_target_scope": "decision_time_hidden_non_structural_bins",
            }
        )
    payload: Dict[str, Any] = {
        "schema": (
            SPATIAL_TARGET_SCHEMA_V2
            if semantic_count is not None
            else SPATIAL_TARGET_SCHEMA
        ),
        "hidden_binary_threshold": threshold,
        "hidden_occupied_count": occupied_count,
        "hidden_cell_count": hidden_count,
        "hidden_occupancy_target": occupancy_target,
        "hidden_occupancy_binary_target": occupancy_target >= threshold,
        "hidden_supervision_mask": hidden_mask.clone(),
        "reachability_target": reachability_target,
        "reachability_measured_mask": measured.clone(),
        "detour_target_m": detour_target,
        "detour_measured_mask": detour_measured,
        "detour_censored_mask": detour_censored,
        "detour_censor_lower_bound_m": torch.full(
            (n, m), float(horizon or 0.0), dtype=torch.float64
        ),
        "discovery_opened_count": opened,
        "observed_mask": observed_mask,
        "hidden_mask": hidden_mask,
        "label_provenance": label_provenance,
    }
    if semantic_count is not None:
        semantic_valid_count = semantic_count.sum(dim=2)
        semantic_target = torch.where(
            semantic_valid_count.unsqueeze(2) > 0,
            semantic_count / semantic_valid_count.unsqueeze(2).clamp_min(1.0),
            torch.zeros_like(semantic_count),
        )
        payload.update(
            {
                "hidden_semantic_class_count": semantic_count,
                "hidden_semantic_valid_count": semantic_valid_count,
                "hidden_semantic_target": semantic_target,
                "hidden_semantic_supervision_mask": semantic_valid_count > 0,
                "hidden_semantic_class_indices": torch.tensor(
                    semantic_indices, dtype=torch.long
                ),
                "semantic_ontology_sha256": str(semantic_ontology_sha256),
            }
        )
    return payload


def add_hidden_semantic_oracle_targets(
    *,
    spatial_targets: Mapping[str, Any],
    hard_map: torch.Tensor,
    anchors_grid: torch.Tensor,
    hidden_semantic_ground_truth_map: torch.Tensor,
    hidden_semantic_class_indices: Sequence[int],
    semantic_ontology_sha256: str,
    semantic_label_source: str,
    semantic_ignore_index: int = -1,
) -> Dict[str, Any]:
    """Upgrade one v1 target payload with label-only hidden semantics.

    This helper supports a write-new-directory sidecar workflow.  It rebuilds
    the hidden-cell counts from the stored decision-time hard map and requires
    them to match the original v1 payload exactly before adding any semantic
    field.  The oracle raster is never added to the world belief or returned
    as a student input.
    """

    from graph_scorer.training.spatial_completion_losses import (
        SPATIAL_TARGET_SCHEMA_V1,
        SPATIAL_TARGET_SCHEMA_V2,
        validate_spatial_completion_targets,
    )

    if spatial_targets.get("schema") != SPATIAL_TARGET_SCHEMA_V1:
        raise ValueError("semantic sidecar input must use spatial target schema v1")
    resolved = validate_spatial_completion_targets(spatial_targets)
    hard = torch.as_tensor(hard_map).detach().cpu()
    semantic_raw = torch.as_tensor(
        hidden_semantic_ground_truth_map
    ).detach().cpu()
    anchors = torch.as_tensor(
        anchors_grid, dtype=torch.long
    ).detach().cpu()
    if hard.dim() != 2 or semantic_raw.shape != hard.shape:
        raise ValueError(
            "hard and semantic oracle maps must be aligned two-dimensional grids"
        )
    if semantic_raw.dtype.is_floating_point:
        if (
            not bool(torch.isfinite(semantic_raw).all())
            or not bool(torch.equal(semantic_raw, semantic_raw.round()))
        ):
            raise ValueError("hidden semantic oracle must contain integer IDs")
    semantic = semantic_raw.to(torch.long)
    pair_shape = tuple(int(value) for value in resolved["hidden_cell_count"].shape[:-2])
    if len(pair_shape) != 2 or tuple(anchors.shape) != (*pair_shape, 2):
        raise ValueError("semantic sidecar anchors must align with target pairs")
    patch_height, patch_width = (
        int(resolved["hidden_cell_count"].shape[-2]),
        int(resolved["hidden_cell_count"].shape[-1]),
    )
    if patch_height <= 0 or patch_height != patch_width:
        raise ValueError("semantic sidecar requires square non-empty target bins")

    provenance = spatial_targets.get("label_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("semantic sidecar requires spatial label provenance")
    native_resolution = float(provenance.get("native_resolution_m", 0.0))
    patch_resolution = float(provenance.get("patch_resolution_m", 0.0))
    pooling_scale = int(provenance.get("pooling_scale", 0))
    if (
        native_resolution <= 0.0
        or patch_resolution < native_resolution
        or pooling_scale <= 0
        or pooling_scale
        != max(1, int(round(patch_resolution / native_resolution)))
    ):
        raise ValueError("semantic sidecar spatial resolution provenance is invalid")

    semantic_indices = tuple(int(value) for value in hidden_semantic_class_indices)
    if (
        len(semantic_indices) <= 1
        or len(set(semantic_indices)) != len(semantic_indices)
        or min(semantic_indices) < 0
        or int(semantic_ignore_index) in semantic_indices
    ):
        raise ValueError(
            "hidden semantic class indices must contain at least two unique valid IDs"
        )
    ontology_hash = str(semantic_ontology_sha256)
    if len(ontology_hash) != 64:
        raise ValueError("hidden semantic oracle requires an ontology SHA-256")
    label_source = str(semantic_label_source).strip()
    if not label_source:
        raise ValueError("hidden semantic oracle requires a label source")

    n, m = pair_shape
    hidden = hard < 0
    capacity = float(pooling_scale * pooling_scale)
    rebuilt_hidden_count = torch.zeros(
        (n, m, patch_height, patch_width), dtype=torch.float64
    )
    semantic_count = torch.zeros(
        (n, m, len(semantic_indices), patch_height, patch_width),
        dtype=torch.float64,
    )
    for robot_index in range(n):
        for frontier_index in range(m):
            anchor_x, anchor_y = (
                int(value) for value in anchors[robot_index, frontier_index]
            )
            half_span = (patch_height // 2) * pooling_scale
            bin_half = pooling_scale // 2
            origin = (
                anchor_x - half_span - bin_half,
                anchor_y - half_span - bin_half,
            )
            rebuilt_hidden_count[robot_index, frontier_index] = torch.round(
                _crop_pool(
                    hidden.to(torch.float64),
                    origin,
                    patch_height,
                    pooling_scale,
                )[0]
                * capacity
            )
            for class_position, class_index in enumerate(semantic_indices):
                semantic_count[
                    robot_index, frontier_index, class_position
                ] = torch.round(
                    _crop_pool(
                        (hidden & (semantic == class_index)).to(torch.float64),
                        origin,
                        patch_height,
                        pooling_scale,
                    )[0]
                    * capacity
                )
    if not torch.equal(
        rebuilt_hidden_count, resolved["hidden_cell_count"].cpu()
    ):
        raise ValueError(
            "semantic sidecar hard map/anchors do not reproduce v1 hidden counts"
        )

    semantic_valid_count = semantic_count.sum(dim=2)
    semantic_target = torch.where(
        semantic_valid_count.unsqueeze(2) > 0,
        semantic_count / semantic_valid_count.unsqueeze(2).clamp_min(1.0),
        torch.zeros_like(semantic_count),
    )
    semantic_bytes = semantic.contiguous().numpy().tobytes()
    upgraded = dict(spatial_targets)
    upgraded["schema"] = SPATIAL_TARGET_SCHEMA_V2
    upgraded["label_provenance"] = {
        **dict(provenance),
        "hidden_semantic_ground_truth_used_as_student_input": False,
        "semantic_label_source": label_source,
        "semantic_ignore_index": int(semantic_ignore_index),
        "semantic_target_scope": "decision_time_hidden_non_structural_bins",
        "semantic_map_tensor_sha256": hashlib.sha256(semantic_bytes).hexdigest(),
    }
    upgraded.update(
        {
            "hidden_semantic_class_count": semantic_count,
            "hidden_semantic_valid_count": semantic_valid_count,
            "hidden_semantic_target": semantic_target,
            "hidden_semantic_supervision_mask": semantic_valid_count > 0,
            "hidden_semantic_class_indices": torch.tensor(
                semantic_indices, dtype=torch.long
            ),
            "semantic_ontology_sha256": ontology_hash,
        }
    )
    # Validate the complete payload before it can be serialized by a sidecar.
    validate_spatial_completion_targets(upgraded)
    return upgraded


__all__ = [
    "FrozenVisualEncoder",
    "FrozenSegFormerEncoder",
    "FEATURE_BOTTLENECK_SCHEMA",
    "GEOMETRY_PATCH_CHANNELS",
    "SEMANTIC_SOURCES",
    "SEMANTIC_ONTOLOGY_CHANNELS",
    "TeamWorldBeliefFuser",
    "WORLD_BELIEF_INPUT_SOURCE",
    "WORLD_BELIEF_SCHEMA",
    "add_hidden_semantic_oracle_targets",
    "build_habitat_gt_g4_mapping",
    "build_spatial_completion_targets_from_maps",
    "fixed_width_feature_bottleneck",
    "habitat_gt_instance_ids_to_probability",
    "lazy_crop_pair_patches",
    "resolve_world_belief_alias",
    "validate_world_belief_snapshot",
]
