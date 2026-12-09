"""Phase 1.15 Aegis Reliability Estimator and adaptive uncertainty suite."""

from ml_research.phase115.reliability_estimator import (
    COMPACT_FEATURE_NAMES,
    EVAL_HORIZON_STEPS,
    dependence_aware_disagreement,
    evaluate_uncertainty_method,
    fit_and_evaluate_reliability_experiment,
)

__all__ = [
    "COMPACT_FEATURE_NAMES",
    "EVAL_HORIZON_STEPS",
    "dependence_aware_disagreement",
    "evaluate_uncertainty_method",
    "fit_and_evaluate_reliability_experiment",
]
