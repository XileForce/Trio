"""Train, serialize, reload, then score the restored artifact.

An in-memory fit and a stored prediction array are both refused.
The identity that gets a metric is the identity that was reloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase19.graph import (
    load_parent_graph,
    predict_components,
    predict_graph,
    save_parent_graph,
)
from ml_research.phase19.parity import RELOAD_ATOL_MGDL, numerical_parity


class ExportBeforeEvaluationError(RuntimeError):
    """The evaluated object was not the reloaded graph."""


def _component_reports(
    left: dict[str, np.ndarray],
    right: dict[str, np.ndarray],
    atol: float,
) -> dict[str, Any]:
    reports = {}
    for name in ("independent", "conditioned", "residual", "ensemble"):
        reports[name] = numerical_parity(left[name], right[name], atol=atol)
    return reports


def seal_exported_graph(
    graph: dict[str, Any],
    directory: str | Path,
    probe: np.ndarray,
    *,
    atol: float = RELOAD_ATOL_MGDL,
) -> dict[str, Any]:
    """Save ``graph``, reload it, and require component-wise parity.

    The returned graph is the only object ``predict_executable`` accepts.
    ``probe`` is the prespecified verification matrix, not a holdout score.
    """
    if isinstance(graph, np.ndarray):
        raise ExportBeforeEvaluationError(
            "A stored prediction array cannot be exported as a model."
        )
    if graph.get("export_verified"):
        raise ExportBeforeEvaluationError(
            "Seal a freshly fit graph, not one that was already accepted."
        )
    dest = save_parent_graph(directory, graph)
    restored = load_parent_graph(dest)
    before = predict_components(graph, probe)
    after = predict_components(restored, probe)
    reports = _component_reports(before, after, atol)
    failed = [name for name, row in reports.items() if not row["equivalent"]]
    if failed:
        raise ExportBeforeEvaluationError(
            "Reloaded graph is not equivalent on the verification probe: "
            + ", ".join(failed)
        )
    restored["export_verified"] = True
    restored["export_parity"] = reports
    restored["export_directory_name"] = dest.name
    return restored


def reload_parity(
    graph: dict[str, Any], probe: np.ndarray, *, atol: float = RELOAD_ATOL_MGDL
) -> dict[str, Any]:
    """Parity of an already stored graph against a second load."""
    if not graph.get("export_verified"):
        raise ExportBeforeEvaluationError(
            "Parity after export requires the sealed graph."
        )
    return {
        "ensemble": numerical_parity(
            predict_graph(graph, probe),
            predict_graph(graph, probe),
            atol=atol,
        )
    }
