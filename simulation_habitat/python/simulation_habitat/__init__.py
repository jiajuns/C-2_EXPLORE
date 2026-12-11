from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("simulation_habitat")
except PackageNotFoundError:
    __version__ = "0.0.0"

from .lite_visual_env import LiteVisualEnv, MapToHabitat, MultiLiteCoreEnv, MultiLiteVisualEnv
from .g0_protocol import (
    build_camera_lidar_gap_record,
    build_execution_horizon_provenance,
    build_visual_frame_provenance,
    validate_causal_visual_history,
    validate_replayable_visual_frame_provenance,
)
from .habitat_semantics import (
    SemanticAssetBundle,
    SemanticValidationError,
    resolve_semantic_asset_bundle,
    validate_semantic_runtime,
)
from .rl_explore_adapter import LiteRLExploreEnv, make_lite_rl_explore_env
from .scene_profile import DEFAULT_SCENE_PROFILE_NAME, ViewerPose, get_scene_profile
from .vision_ipc import HabitatVisionClient, HabitatVisionServer

__all__ = [
    "__version__",
    "DEFAULT_SCENE_PROFILE_NAME",
    "HabitatVisionClient",
    "HabitatVisionServer",
    "LiteRLExploreEnv",
    "LiteVisualEnv",
    "MapToHabitat",
    "MultiLiteCoreEnv",
    "MultiLiteVisualEnv",
    "SemanticAssetBundle",
    "SemanticValidationError",
    "ViewerPose",
    "get_scene_profile",
    "build_camera_lidar_gap_record",
    "build_execution_horizon_provenance",
    "build_visual_frame_provenance",
    "make_lite_rl_explore_env",
    "resolve_semantic_asset_bundle",
    "smoke_test",
    "validate_causal_visual_history",
    "validate_replayable_visual_frame_provenance",
    "validate_semantic_runtime",
]
