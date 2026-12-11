"""graph_scorer: Learned collaborative scorer for multi-robot exploration."""

__version__ = "0.1.0"

try:
    from .model.scorer import CollaborativeScorer
except Exception:
    CollaborativeScorer = None  # type: ignore[assignment,misc]

try:
    from .graph.builder import ScorerGraphBuilder
except Exception:
    ScorerGraphBuilder = None  # type: ignore[assignment,misc]

try:
    from .assignment import solve_assignment
except Exception:
    solve_assignment = None  # type: ignore[assignment,misc]

__all__ = ["CollaborativeScorer", "ScorerGraphBuilder", "solve_assignment"]
