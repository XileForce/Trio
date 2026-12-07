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


CORE_OOD_FEATURES: tuple[str, ...] = (
    "bg_now",
    "bg_delta_15m",
    "bg_roc_15m",
    "bg_std_3h",
    "iob_u",
)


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
        self.train_scale: np.ndarray | None = None
        self.ood_col_indices: list[int] = []

    def fit_ood_reference(
        self,
        x_train: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> AbstentionGate:
        """Compute train-only robust median/scale on core physiological cols."""
        n_rows, n_cols = x_train.shape
        if feature_names is not None:
            idx_map = {n: i for i, n in enumerate(feature_names)}
            cand_cols = [idx_map[c] for c in CORE_OOD_FEATURES if c in idx_map]
        else:
            cand_cols = list(range(n_cols))

        kept_cols: list[int] = []
        meds: list[float] = []
        scales: list[float] = []
        for col in cand_cols:
            vals = x_train[:, col]
            valid = ~np.isnan(vals)
            if n_rows == 0 or (np.sum(valid) / n_rows) < 0.5:
                continue
            v = vals[valid]
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            std = float(np.std(v))
            scale = max(1.4826 * mad, std)
            if scale < 1e-6:
                continue
            kept_cols.append(col)
            meds.append(med)
            scales.append(scale)

        self.ood_col_indices = kept_cols
        self.train_median = np.asarray(meds, dtype=np.float64)
        self.train_scale = np.asarray(scales, dtype=np.float64)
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
        roc = x[:, idx_map["bg_roc_15m"]] if "bg_roc_15m" in idx_map else None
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

        # Compute OOD z-score strictly on core physiological features
        ood_mask = np.zeros(n, dtype=bool)
        if (
            self.ood_col_indices
            and self.train_median is not None
            and self.train_scale is not None
        ):
            sub_x = x[:, self.ood_col_indices]
            z = np.abs(sub_x - self.train_median) / self.train_scale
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
            if self.requires_insulin:
                if ins_cov is None or ins_cov[i] <= 0.0:
                    abstained[i] = True
                    reasons[i] = "ABSTAIN_MISSING_REQUIRED_INSULIN"
                    continue
                if ins_cov[i] < 2.0:
                    abstained[i] = True
                    reasons[i] = "ABSTAIN_INCOMPLETE_INSULIN_HISTORY"
                    continue
            roc_ood = (
                roc is not None and not np.isnan(roc[i]) and abs(roc[i]) > 10.0
            )
            if (
                bg[i] < self.config.abstention.ood_bg_min
                or bg[i] > self.config.abstention.ood_bg_max
                or roc_ood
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
