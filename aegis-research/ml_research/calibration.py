"""Split-conformal interval calibration and mandatory safety abstention."""

from __future__ import annotations

import math

import numpy as np

from ml_research.config import Phase1Config


class SplitConformalCalibrator:
    """Finite-sample split-conformalized quantile regression calibrator."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 0.0

    def fit(
        self, y_cal: np.ndarray, lo_cal: np.ndarray, hi_cal: np.ndarray
    ) -> SplitConformalCalibrator:
        """Compute conformal padding q_hat on non-abstained calibration rows."""
        valid = ~np.isnan(y_cal) & ~np.isnan(lo_cal) & ~np.isnan(hi_cal)
        n_cal = int(np.sum(valid))
        if n_cal == 0:
            self.q_hat = 0.0
            return self
        scores = np.maximum(
            lo_cal[valid] - y_cal[valid], y_cal[valid] - hi_cal[valid]
        )
        level = min(1.0, math.ceil((n_cal + 1) * (1.0 - self.alpha)) / n_cal)
        self.q_hat = float(np.quantile(scores, level))
        return self

    def transform(
        self, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply conformal padding to prediction intervals."""
        return lo - self.q_hat, hi + self.q_hat


class AbstentionGate:
    """Mandatory abstention logic with deterministic reason codes."""

    def __init__(
        self,
        config: Phase1Config,
        requires_insulin: bool,
        max_width_mgdl: float | None = None,
    ) -> None:
        self.config = config
        self.requires_insulin = requires_insulin
        self.max_width_mgdl = max_width_mgdl
        self.train_median: np.ndarray | None = None
        self.train_std: np.ndarray | None = None

    def fit_ood_reference(self, x_train: np.ndarray) -> AbstentionGate:
        """Compute train-only feature median/std for OOD z-score checks."""
        with np.errstate(all="ignore"):
            med = np.nanmedian(x_train, axis=0)
            std = np.nanstd(x_train, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        std = np.where((np.isnan(std)) | (std < 1e-6), 1.0, std)
        self.train_median = med
        self.train_std = std
        return self

    def evaluate(
        self,
        x: np.ndarray,
        feature_names: list[str],
        lo: np.ndarray | None = None,
        hi: np.ndarray | None = None,
        expected_n_features: int | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Return (abstained_bool_mask, reason_code_per_row)."""
        n = x.shape[0]
        reasons = ["OK"] * n
        abstained = np.zeros(n, dtype=bool)

        if (
            expected_n_features is not None
            and x.shape[1] != expected_n_features
        ):
            return np.ones(n, dtype=bool), ["ABSTAIN_SCHEMA_MISMATCH"] * n

        idx_map = {name: idx for idx, name in enumerate(feature_names)}
        bg = x[:, idx_map["bg_now"]] if "bg_now" in idx_map else None
        age = x[:, idx_map["cgm_age_sec"]] if "cgm_age_sec" in idx_map else None
        warm = (
            x[:, idx_map["is_post_gap_warmup"]]
            if "is_post_gap_warmup" in idx_map
            else None
        )
        ins_cov = (
            x[:, idx_map["insulin_coverage_code"]]
            if "insulin_coverage_code" in idx_map
            else None
        )

        # Compute OOD z-score on non-NaN core features if fitted
        ood_mask = np.zeros(n, dtype=bool)
        if self.train_median is not None and self.train_std is not None:
            z = np.abs(x - self.train_median) / self.train_std
            with np.errstate(all="ignore"):
                max_z = np.nanmax(z, axis=1)
            ood_mask = (~np.isnan(max_z)) & (
                max_z > self.config.abstention.ood_z_max
            )

        for i in range(n):
            if bg is None or age is None:
                abstained[i] = True
                reasons[i] = "ABSTAIN_SCHEMA_MISMATCH"
                continue
            if (
                np.isnan(bg[i])
                or np.isnan(age[i])
                or age[i] > self.config.abstention.max_cgm_age_sec
            ):
                abstained[i] = True
                reasons[i] = "ABSTAIN_STALE_OR_MISSING_CGM"
                continue
            if warm is not None and warm[i] == 1.0:
                abstained[i] = True
                reasons[i] = "ABSTAIN_POST_GAP_WARMUP"
                continue
            if self.requires_insulin and (ins_cov is None or ins_cov[i] <= 0.0):
                abstained[i] = True
                reasons[i] = "ABSTAIN_MISSING_REQUIRED_INSULIN"
                continue
            if (
                bg[i] < self.config.abstention.ood_bg_min
                or bg[i] > self.config.abstention.ood_bg_max
                or ood_mask[i]
            ):
                abstained[i] = True
                reasons[i] = "ABSTAIN_OOD_INPUT"
                continue
            if (
                self.max_width_mgdl is not None
                and lo is not None
                and hi is not None
                and (
                    np.isnan(lo[i])
                    or np.isnan(hi[i])
                    or (hi[i] - lo[i]) > self.max_width_mgdl
                )
            ):
                abstained[i] = True
                reasons[i] = "ABSTAIN_INTERVAL_TOO_WIDE"
                continue

        return abstained, reasons
