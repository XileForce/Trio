"""Phase 1.9 baseline restoration, parity, and feature audit.

Personalized weights stay under ``models_local``. This package scores
only a graph that has been saved and loaded back.
"""

from ml_research.phase19.export_gate import (
    ExportBeforeEvaluationError,
    seal_exported_graph,
)
from ml_research.phase19.graph import predict_executable

__all__ = [
    "ExportBeforeEvaluationError",
    "predict_executable",
    "seal_exported_graph",
]
