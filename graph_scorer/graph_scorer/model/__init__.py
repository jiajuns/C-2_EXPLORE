"""
model - Graph-based collaborative frontier assignment model components.

v2.2 Phase 1 architecture:
- GraphFloorEncoder: GNN encoder for robot/frontier/visited graph
- RobotContextEncoder: temporal intent encoder
- CollaborativeScorer: score_mid → score + 6 auxiliary heads
- ScoreRepresentationTrunk: residual FFN producing score_mid
- rule_score: rule-based pseudo-score computation
"""

from .encoder import (
    AdapterRGCNConv,
    GraphFloorEncoder,
    RobotSelfAttention,
    VisitedGraphTransformerEncoder,
    VisitedGraphTransformerLayer,
)
from .path_refinement import PathEvidenceEncoder, PathRefinementBlock
from .rc_encoder import RobotContextEncoder
from .fusion import SpatiotemporalFusionNeck
from .ablations import (
    ABLATION_SCHEMA,
    CurrentRobotContextEncoder,
    HomogeneousGraphFloorEncoder,
    ScorerAblation,
    apply_scorer_ablation_config,
    resolve_scorer_ablation,
)
from .heads import (
    CommRiskHead,
    ComputeDelayHead,
    DeltaFrontierOpportunityHead,
    EnergyUsedHead,
    HasExplorationEventHead,
    PairwiseMLPHead,
    ScoreHead,
    ScoreRepresentationTrunk,
    SwitchAdvantageHead,
    TargetFrontierValidT1Head,
    # Legacy heads (kept for tests/compat)
    BatteryDrainHead,
    CommPredictionHead,
    CommResidualHead,
    ComputeCostHurdleHead,
    FutureCoverageGainHead,
    FutureExecutedPathLengthHead,
    FutureProgressRateHead,
    HurdleGainHead,
    RemainingDistanceHead,
    RemainingDistancePositiveHead,
    ResourceCostPredictionHead,
    TargetRegionOutcomeHead,
)
from .rule_score import compute_rule_score, compute_frontier_potential
from .scorer import CollaborativeScorer

__all__ = [
    # v2.2 core
    'CollaborativeScorer',
    'ScoreRepresentationTrunk',
    'compute_rule_score',
    'compute_frontier_potential',
    # v2.2 heads
    'HasExplorationEventHead',
    'DeltaFrontierOpportunityHead',
    'TargetFrontierValidT1Head',
    'EnergyUsedHead',
    'ComputeDelayHead',
    'CommRiskHead',
    'SwitchAdvantageHead',
    # Encoder
    'GraphFloorEncoder',
    'AdapterRGCNConv',
    'RobotSelfAttention',
    'VisitedGraphTransformerEncoder',
    'VisitedGraphTransformerLayer',
    'RobotContextEncoder',
    'SpatiotemporalFusionNeck',
    'PathEvidenceEncoder',
    'PathRefinementBlock',
    'ABLATION_SCHEMA',
    'CurrentRobotContextEncoder',
    'HomogeneousGraphFloorEncoder',
    'ScorerAblation',
    'apply_scorer_ablation_config',
    'resolve_scorer_ablation',
    'ScoreHead',
    'PairwiseMLPHead',
    # Legacy
    'BatteryDrainHead',
    'CommPredictionHead',
    'CommResidualHead',
    'ComputeCostHurdleHead',
    'FutureCoverageGainHead',
    'HurdleGainHead',
    'FutureExecutedPathLengthHead',
    'FutureProgressRateHead',
    'RemainingDistanceHead',
    'RemainingDistancePositiveHead',
    'ResourceCostPredictionHead',
    'TargetRegionOutcomeHead',
]
