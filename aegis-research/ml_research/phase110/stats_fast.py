"""Reuse masks, absolute errors, and elapsed-time bootstrap draws.

The draw is still the elapsed-time block draw. An IID resample is not a
substitute. The readable definitions stay in ``phase18.paired`` and
``phase19.wave3_metrics``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase18.paired import (
    ELAPSED_BLOCKS_SECONDS,
    OBSERVATION_BLOCKS,
    STEP_SECONDS,
    _round,
    error_summary,
    finite_cells,
    paired_mae_improvement,
    row_path_mae,
)
from ml_research.phase19.wave3_metrics import (
    HORIZON_MINUTES,
    MIN_SUBGROUP,
    horizon_table,
    masked_mae,
    subgroup_masks,
)


class ScoreWorkspace:
    """One target matrix, many predictions. Shared draws stay put."""

    def __init__(
        self,
        y_true: np.ndarray,
        origins: np.ndarray,
        *,
        n_boot: int = 400,
        seed: int = 42,
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=np.float64)
        self.origins = np.asarray(origins, dtype=np.int64)
        if self.y_true.shape[0] != self.origins.shape[0]:
            raise ValueError("Targets and origins have different lengths.")
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self._residual: dict[str, np.ndarray] = {}
        self._finite: dict[str, np.ndarray] = {}
        self._row_mae: dict[str, np.ndarray] = {}
        self._subgroups: dict[str, np.ndarray] | None = None
        self._draws: dict[tuple[str, int, int, int, int], np.ndarray] = {}
        self.row_mae_builds = 0
        self.draw_builds = 0
        self.subgroup_builds = 0

    def residual(
        self, name: str, y_pred: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._residual:
            ok = finite_cells(self.y_true, y_pred)
            delta = np.asarray(y_pred, dtype=np.float64) - self.y_true
            self._finite[name] = ok
            self._residual[name] = np.where(ok, delta, np.nan)
        return self._residual[name], self._finite[name]

    def row_mae(self, name: str, y_pred: np.ndarray) -> np.ndarray:
        if name not in self._row_mae:
            self.row_mae_builds += 1
            self._row_mae[name] = row_path_mae(self.y_true, y_pred)
        return self._row_mae[name]

    def summary(self, name: str, y_pred: np.ndarray) -> dict[str, Any]:
        residual, finite = self.residual(name, y_pred)
        return _summarize(residual, finite)

    def horizons(
        self, name: str, y_pred: np.ndarray
    ) -> dict[str, dict[str, Any]]:
        residual, finite = self.residual(name, y_pred)
        out: dict[str, dict[str, Any]] = {}
        for minute in HORIZON_MINUTES:
            step = int(minute) // 5 - 1
            if step < 0 or step >= residual.shape[1]:
                out[str(minute)] = {"status": "NOT_PROVIDED", "n": 0}
                continue
            column = residual[:, step : step + 1]
            mask = finite[:, step : step + 1]
            scored = _summarize(column, mask)
            scored["status"] = "SCORED" if scored["n"] else "NOT_PROVIDED"
            out[str(minute)] = scored
        return out

    def subgroups(
        self, origin_glucose: np.ndarray, exercise: np.ndarray
    ) -> dict[str, np.ndarray]:
        if self._subgroups is None:
            self.subgroup_builds += 1
            self._subgroups = subgroup_masks(
                self.y_true, origin_glucose, exercise
            )
        return self._subgroups

    def masked(
        self, name: str, y_pred: np.ndarray, mask: np.ndarray
    ) -> dict[str, Any]:
        use = np.asarray(mask, dtype=bool)
        n = int(np.sum(use))
        if n < MIN_SUBGROUP:
            return {
                "status": "INSUFFICIENT_EVIDENCE",
                "n": n,
                "thresholds_tuned": False,
            }
        residual, finite = self.residual(name, y_pred)
        scored = _summarize(residual[use], finite[use])
        scored["status"] = "SCORED"
        scored["thresholds_tuned"] = False
        return scored

    def paired(
        self,
        candidate: str,
        baseline: str,
        candidate_pred: np.ndarray,
        baseline_pred: np.ndarray,
    ) -> dict[str, Any]:
        """Baseline path MAE minus candidate path MAE. Draws are cached."""
        left = self.row_mae(baseline, baseline_pred)
        right = self.row_mae(candidate, candidate_pred)
        shared = np.isfinite(left) & np.isfinite(right)
        delta = np.full(left.shape[0], np.nan, dtype=np.float64)
        delta[shared] = left[shared] - right[shared]
        summary: dict[str, Any] = {
            "n_paired_rows": int(np.sum(shared)),
            "baseline_mae": _round(float(np.mean(left[shared])))
            if np.any(shared)
            else None,
            "model_mae": _round(float(np.mean(right[shared])))
            if np.any(shared)
            else None,
            "improvement_mgdl": _round(float(np.mean(delta[shared])))
            if np.any(shared)
            else None,
        }
        summary["intervals"] = self._sensitivity(delta)
        return summary

    def reference_paired(
        self, candidate_pred: np.ndarray, baseline_pred: np.ndarray
    ) -> dict[str, Any]:
        """The readable paired report, for parity checks."""
        return paired_mae_improvement(
            self.y_true,
            candidate_pred,
            baseline_pred,
            self.origins,
            n_boot=self.n_boot,
            seed=self.seed,
        )

    def reference_summary(self, y_pred: np.ndarray) -> dict[str, Any]:
        return error_summary(self.y_true, y_pred)

    def reference_horizons(
        self, y_pred: np.ndarray
    ) -> dict[str, dict[str, Any]]:
        return horizon_table(self.y_true, y_pred)

    def reference_masked(
        self, y_pred: np.ndarray, mask: np.ndarray
    ) -> dict[str, Any]:
        return masked_mae(self.y_true, y_pred, mask)

    def _sensitivity(self, delta: np.ndarray) -> dict[str, Any]:
        observation = [
            self._observation_ci(delta, width) for width in OBSERVATION_BLOCKS
        ]
        elapsed = [
            self._elapsed_ci(delta, width) for width in ELAPSED_BLOCKS_SECONDS
        ]
        return {"observation_blocks": observation, "elapsed_blocks": elapsed}

    def _bootstrap_draws(
        self, kind: str, n_values: int, n_blocks: int
    ) -> np.ndarray:
        key = (kind, int(n_values), int(n_blocks), self.n_boot, self.seed)
        found = self._draws.get(key)
        if found is not None:
            return found
        self.draw_builds += 1
        rng = np.random.default_rng(self.seed)
        if kind == "elapsed":
            drawn = rng.integers(0, n_blocks, size=(self.n_boot, n_blocks))
        elif kind == "observation":
            drawn = rng.integers(0, n_values, size=(self.n_boot, n_blocks))
        else:
            raise ValueError(f"Unknown bootstrap {kind}.")
        self._draws[key] = drawn
        return drawn

    def _elapsed_ci(
        self, values: np.ndarray, block_seconds: int
    ) -> dict[str, Any]:
        x = np.asarray(values, dtype=np.float64)
        times = self.origins
        ok = np.isfinite(x)
        x = x[ok]
        times = times[ok]
        n = int(x.shape[0])
        if n < 20:
            return {"status": "INSUFFICIENT_DATA", "n": n}
        if int(block_seconds) < int(STEP_SECONDS):
            raise ValueError("Elapsed block is shorter than one step.")
        block_id = times // int(block_seconds)
        order = np.argsort(block_id, kind="mergesort")
        block_id = block_id[order]
        x = x[order]
        change = np.flatnonzero(np.diff(block_id)) + 1
        starts = np.concatenate(([0], change))
        stops = np.concatenate((change, [n]))
        sums = np.add.reduceat(x, starts)
        counts = (stops - starts).astype(np.float64)
        n_blocks = int(starts.shape[0])
        if n_blocks < 8:
            return {
                "status": "INSUFFICIENT_DATA",
                "n": n,
                "n_blocks": n_blocks,
                "block_elapsed_seconds": int(block_seconds),
            }
        point = float(np.mean(x))
        drawn = self._bootstrap_draws("elapsed", n, n_blocks)
        means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
        nominal = max(1, int(round(int(block_seconds) / int(STEP_SECONDS))))
        return {
            "status": "SCORED",
            "n": n,
            "mean": _round(point),
            "ci95_lo": _round(float(np.quantile(means, 0.025))),
            "ci95_hi": _round(float(np.quantile(means, 0.975))),
            "block_elapsed_seconds": int(block_seconds),
            "block_observations_nominal": nominal,
            "block_observations_median": int(np.median(counts)),
            "n_blocks": n_blocks,
            "n_boot": self.n_boot,
            "method": "elapsed_time_blocks",
        }

    def _observation_ci(
        self, values: np.ndarray, block_observations: int
    ) -> dict[str, Any]:
        x = np.asarray(values, dtype=np.float64)
        x = x[np.isfinite(x)]
        n = int(x.shape[0])
        if n < 20:
            return {"status": "INSUFFICIENT_DATA", "n": n}
        point = float(np.mean(x))
        width = min(int(block_observations), n)
        n_blocks = max(1, int(np.ceil(n / width)))
        drawn = self._bootstrap_draws("observation", n, n_blocks)
        means = _circular_from_draws(x, width, drawn)
        return {
            "status": "SCORED",
            "n": n,
            "mean": _round(point),
            "ci95_lo": _round(float(np.quantile(means, 0.025))),
            "ci95_hi": _round(float(np.quantile(means, 0.975))),
            "block_observations": int(width),
            "block_elapsed_seconds": int(width * int(STEP_SECONDS)),
            "n_boot": self.n_boot,
            "method": "circular_observation_blocks",
        }


def _circular_from_draws(
    values: np.ndarray, width: int, starts: np.ndarray
) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    n = int(x.shape[0])
    n_blocks = int(starts.shape[1])
    rem = n - (n_blocks - 1) * width
    extended = np.concatenate((x, x[:width]))
    prefix = np.concatenate(([0.0], np.cumsum(extended)))
    full = prefix[width : n + width] - prefix[:n]
    last = prefix[rem : n + rem] - prefix[:n]
    if n_blocks == 1:
        totals = last[starts[:, 0]]
        counts = np.full(starts.shape[0], rem, dtype=np.float64)
    else:
        totals = full[starts[:, :-1]].sum(axis=1) + last[starts[:, -1]]
        counts = np.full(
            starts.shape[0], (n_blocks - 1) * width + rem, dtype=np.float64
        )
    return totals / counts


def _summarize(residual: np.ndarray, finite: np.ndarray) -> dict[str, Any]:
    ok = np.asarray(finite, dtype=bool)
    n = int(np.sum(ok))
    if n == 0:
        return {
            "n": 0,
            "n_rows": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "median_ae": None,
            "p90_ae": None,
            "p95_ae": None,
            "p99_ae": None,
        }
    values = np.asarray(residual, dtype=np.float64)[ok]
    absolute = np.abs(values)
    rows = np.any(ok, axis=1) if ok.ndim == 2 else ok
    return {
        "n": n,
        "n_rows": int(np.sum(rows)),
        "mae": _round(float(np.mean(absolute))),
        "rmse": _round(float(np.sqrt(np.mean(values * values)))),
        "bias": _round(float(np.mean(values))),
        "median_ae": _round(float(np.median(absolute))),
        "p90_ae": _round(float(np.quantile(absolute, 0.90))),
        "p95_ae": _round(float(np.quantile(absolute, 0.95))),
        "p99_ae": _round(float(np.quantile(absolute, 0.99))),
    }
