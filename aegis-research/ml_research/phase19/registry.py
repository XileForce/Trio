"""Versioned causal feature registry for Phase 1.9."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ml_research.phase19.context_math import CONTEXT_NAMES
from ml_research.phase19.glucose_math import family_of, glucose_names
from ml_research.phase19.parameters import (
    AVAILABILITY_SCENARIO,
    PRECISION,
    PREPROCESSING_VERSION,
    REGISTRY_VERSION,
)


@dataclass(frozen=True)
class FeatureAvailabilityContract:
    """When a source row is allowed to affect a cutoff."""

    scenario: str
    availability_field: str
    rule: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureSpec:
    """One column. Parameters are ordered pairs so the spec can be hashed."""

    name: str
    family_id: str
    definition: str
    dependencies: tuple[str, ...]
    units: str
    lookback_minutes: int
    min_observations: int
    warmup_minutes: int
    missingness: str
    availability: str
    precision: str
    preprocessing_version: str
    parameters: tuple[tuple[str, str], ...]
    experimental: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dependencies"] = list(self.dependencies)
        payload["parameters"] = [list(item) for item in self.parameters]
        return payload


@dataclass(frozen=True)
class FeatureFamily:
    family_id: str
    title: str
    specs: tuple[FeatureSpec, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "title": self.title,
            "specs": [spec.as_dict() for spec in self.specs],
        }


@dataclass(frozen=True)
class FeatureComputationVersion:
    registry_version: str
    preprocessing_version: str
    code_fingerprint: str
    numerical_precision: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureSetManifest:
    """Identity of one ordered feature matrix. Origins stay hashed."""

    version: FeatureComputationVersion
    names: tuple[str, ...]
    families: tuple[str, ...]
    parameters: tuple[tuple[str, str], ...]
    input_schema: str
    availability_scenario: str
    source_fingerprint: str
    origin_identity: str
    numerical_precision: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version.as_dict(),
            "names": list(self.names),
            "families": list(self.families),
            "parameters": [list(item) for item in self.parameters],
            "input_schema": self.input_schema,
            "availability_scenario": self.availability_scenario,
            "source_fingerprint": self.source_fingerprint,
            "origin_identity": self.origin_identity,
            "numerical_precision": self.numerical_precision,
        }


@dataclass(frozen=True)
class FeatureCoverageReport:
    name: str
    finite_fraction: float
    missing_fraction: float
    n_rows: int

    def as_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


CAUSAL_AVAILABILITY = FeatureAvailabilityContract(
    scenario=AVAILABILITY_SCENARIO,
    availability_field="available_utc",
    rule=(
        "A source row is visible only when available_utc is at or before "
        "the cutoff and the event has started. Incomplete intervals are "
        "omitted. Missing values stay NaN."
    ),
)

_FAMILY_TITLES = {
    "A": "Multi-scale trend and momentum",
    "B": "Moving averages and smoothing",
    "C": "MACD-style momentum",
    "D": "Volatility and relative position",
    "E": "Curvature and turning points",
    "F": "WaveTrend, RSI, and stochastic position",
    "G": "Causal multi-scale temporal structure",
    "circadian": "Circadian context",
    "wearable_sleep": "Exercise, heart rate, sleep, and meals",
}


def _spec(
    name: str,
    family_id: str,
    definition: str,
    *,
    lookback: int,
    min_obs: int,
    units: str,
    dependencies: tuple[str, ...] = ("glucose",),
    experimental: bool = False,
) -> FeatureSpec:
    return FeatureSpec(
        name=name,
        family_id=family_id,
        definition=definition,
        dependencies=dependencies,
        units=units,
        lookback_minutes=int(lookback),
        min_observations=int(min_obs),
        warmup_minutes=int(lookback),
        missingness="nan_not_zero",
        availability=CAUSAL_AVAILABILITY.scenario,
        precision=PRECISION,
        preprocessing_version=PREPROCESSING_VERSION,
        parameters=(
            ("lookback_minutes", str(lookback)),
            ("min_observations", str(min_obs)),
            ("denominator_eps", "1e-6"),
        ),
        experimental=experimental,
    )


def _glucose_definition(name: str) -> tuple[str, str, int, int]:
    if name.startswith("a_change_"):
        return (
            "Trailing glucose change.",
            "mg/dL",
            int(name.split("_")[-1][:-1]),
            2,
        )
    if name.startswith("a_roc_"):
        return (
            "Change divided by its lookback.",
            "mg/dL/min",
            int(name.split("_")[-1][:-1]),
            2,
        )
    if name.startswith("a_ols_"):
        return (
            "Trailing ordinary-least-squares slope.",
            "mg/dL/min",
            int(name.split("_")[-1][:-1]),
            4,
        )
    if (
        name.startswith("b_sma_")
        or name.startswith("b_ema_")
        or name.startswith("b_ewa_")
    ):
        kind = name.split("_")[1]
        text = {
            "sma": "Trailing mean, skipping missing samples.",
            "ema": "Span exponential average, skipping missing samples.",
            "ewa": "Time-aware exponential average across gaps.",
        }[kind]
        return text, "mg/dL", int(name.split("_")[-1][:-1]), 3
    if name.startswith("d_std_"):
        return (
            "Trailing sample standard deviation.",
            "mg/dL",
            int(name.split("_")[-1][:-1]),
            5,
        )
    if name.startswith("d_zscore_"):
        return (
            "Trailing z-score. Near-zero scale stays missing.",
            "z",
            int(name.split("_")[-1][:-1]),
            5,
        )
    table = {
        "a_slope_diff_30_120": (
            "Short slope minus long slope.",
            "mg/dL/min",
            120,
            4,
        ),
        "a_momentum_consistency": (
            "Agreement of 5, 15, and 30 minute rates.",
            "indicator",
            30,
            2,
        ),
        "a_directional_persistence_60m": (
            "Share of recent steps matching the latest sign.",
            "fraction",
            60,
            2,
        ),
        "a_fraction_rising_60m": (
            "Share of positive steps.",
            "fraction",
            60,
            2,
        ),
        "a_fraction_falling_60m": (
            "Share of negative steps.",
            "fraction",
            60,
            2,
        ),
        "a_trend_duration_min": (
            "Consecutive minutes of the latest direction.",
            "min",
            1440,
            2,
        ),
        "b_minus_sma_60m": (
            "Current glucose minus the 60-minute mean.",
            "mg/dL",
            60,
            3,
        ),
        "b_minus_ewa_60m": (
            "Current glucose minus the 60-minute time-aware average.",
            "mg/dL",
            60,
            3,
        ),
        "b_minus_sma_180m": (
            "Current glucose minus the 180-minute mean.",
            "mg/dL",
            180,
            3,
        ),
        "b_fast_slow_sma_15_60": (
            "15-minute mean minus 60-minute mean.",
            "mg/dL",
            60,
            3,
        ),
        "b_fast_slow_ewa_30_120": (
            "30-minute average minus 120-minute average.",
            "mg/dL",
            120,
            3,
        ),
        "b_sma_slope_60m": (
            "Change in the 60-minute mean over 15 minutes.",
            "mg/dL/min",
            75,
            3,
        ),
        "b_divergence_sma_60": (
            "Sign disagreement between glucose and the fast mean.",
            "indicator",
            60,
            3,
        ),
        "c_macd": (
            "Fast time-aware average minus slow average.",
            "mg/dL",
            120,
            3,
        ),
        "c_macd_signal": (
            "Time-aware average of the MACD value.",
            "mg/dL",
            120,
            3,
        ),
        "c_macd_hist": ("MACD minus its signal.", "mg/dL", 120, 3),
        "c_macd_hist_change": (
            "One-step change in the MACD histogram.",
            "mg/dL",
            120,
            3,
        ),
        "c_macd_divergence": (
            "Sign disagreement between glucose change and MACD change.",
            "indicator",
            120,
            3,
        ),
        "d_mad_60m": ("Median absolute deviation.", "mg/dL", 60, 5),
        "d_iqr_60m": ("Interquartile range.", "mg/dL", 60, 5),
        "d_range_60m": ("Trailing max minus trailing min.", "mg/dL", 60, 3),
        "d_ewa_vol_60m": (
            "Square root of the time-aware second moment.",
            "mg/dL",
            60,
            5,
        ),
        "d_vol_ratio_30_180": (
            "30-minute volatility over 180-minute volatility.",
            "ratio",
            180,
            5,
        ),
        "d_range_pos_60m": (
            "Position inside the trailing range.",
            "fraction",
            60,
            3,
        ),
        "d_boll_dist_60m": (
            "Distance from the mean in band units.",
            "z",
            60,
            5,
        ),
        "d_boll_width_60m": (
            "Band width relative to the mean.",
            "fraction",
            60,
            5,
        ),
        "d_boll_expansion_60m": (
            "Current band width over the width 30 minutes earlier.",
            "ratio",
            90,
            5,
        ),
        "e_d1": ("One-step glucose difference.", "mg/dL", 5, 2),
        "e_d2": ("Second difference.", "mg/dL", 10, 3),
        "e_smoothed_slope_change": (
            "Change in the 15-minute slope.",
            "mg/dL/min",
            30,
            4,
        ),
        "e_curvature": (
            "Second difference of the 15-minute mean.",
            "mg/dL",
            45,
            3,
        ),
        "e_accel_diff": (
            "Short second difference minus a longer one.",
            "mg/dL",
            60,
            3,
        ),
        "e_slope_sign_persistence": (
            "Persistence of the one-step sign.",
            "fraction",
            60,
            2,
        ),
        "e_consistency_change": (
            "Change in directional persistence.",
            "fraction",
            90,
            2,
        ),
        "e_min_since_trail_max": (
            "Minutes since the latest trailing maximum.",
            "min",
            120,
            1,
        ),
        "e_min_since_trail_min": (
            "Minutes since the latest trailing minimum.",
            "min",
            120,
            1,
        ),
        "e_dist_trail_max": (
            "Glucose minus the trailing maximum.",
            "mg/dL",
            120,
            1,
        ),
        "e_dist_trail_min": (
            "Glucose minus the trailing minimum.",
            "mg/dL",
            120,
            1,
        ),
        "e_rise_duration_min": ("Consecutive rising minutes.", "min", 1440, 2),
        "e_decline_duration_min": (
            "Consecutive falling minutes.",
            "min",
            1440,
            2,
        ),
        "e_elevation_duration_min": (
            "Consecutive minutes above the trailing mean.",
            "min",
            180,
            3,
        ),
        "e_trend_deviation_60m": (
            "Residual from the trailing linear trend.",
            "mg/dL",
            60,
            4,
        ),
        "f_rsi_14": (
            "Wilder RSI on glucose changes. No prices are invented.",
            "index",
            70,
            14,
        ),
        "f_wt1": (
            "WaveTrend line using glucose as the only price.",
            "index",
            1440,
            10,
        ),
        "f_wt2": ("Short mean of the WaveTrend line.", "index", 1440, 10),
        "f_stoch_60m": (
            "Trailing range position. Compared with the simpler z-score.",
            "fraction",
            60,
            3,
        ),
        "g_acf_lag1": (
            "Lag-1 autocorrelation inside the trailing window.",
            "correlation",
            1440,
            8,
        ),
        "g_acf_lag12": (
            "Lag-12 autocorrelation inside the trailing window.",
            "correlation",
            1440,
            8,
        ),
        "g_regularity": (
            "Inverse gap variation of observed samples.",
            "index",
            1440,
            8,
        ),
        "g_haar_detail_1": (
            "Energy of the first trailing Haar detail band.",
            "mg/dL^2",
            320,
            8,
        ),
        "g_haar_detail_2": (
            "Energy of the second trailing Haar detail band.",
            "mg/dL^2",
            320,
            8,
        ),
        "g_diff_entropy": (
            "Histogram entropy of past differences. Edges are prespecified.",
            "nats",
            1440,
            8,
        ),
    }
    if name not in table:
        raise KeyError(name)
    return table[name]


def _context_definition(
    name: str,
) -> tuple[str, str, int, int, tuple[str, ...]]:
    table = {
        "circ_harmonic2_sin": (
            "Second circadian sine harmonic.",
            "unitless",
            0,
            1,
            ("local_hour",),
        ),
        "circ_harmonic2_cos": (
            "Second circadian cosine harmonic.",
            "unitless",
            0,
            1,
            ("local_hour",),
        ),
        "circ_tod_deviation": (
            "Glucose minus the train-only hour mean.",
            "mg/dL",
            0,
            50,
            ("glucose", "local_hour"),
        ),
        "circ_tod_variability": (
            "Train-only standard deviation for this hour.",
            "mg/dL",
            0,
            50,
            ("glucose", "local_hour"),
        ),
        "circ_prev_day_glucose": (
            "Glucose 24 hours earlier, if it was already available.",
            "mg/dL",
            1440,
            1,
            ("glucose",),
        ),
        "circ_is_weekend": (
            "Local Saturday or Sunday.",
            "indicator",
            0,
            1,
            ("day_of_week",),
        ),
        "ex_kcal_6h": (
            "Prorated active energy over 6 hours.",
            "kcal",
            360,
            1,
            ("active_energy",),
        ),
        "ex_kcal_12h": (
            "Prorated active energy over 12 hours.",
            "kcal",
            720,
            1,
            ("active_energy",),
        ),
        "ex_kcal_24h": (
            "Prorated active energy over 24 hours.",
            "kcal",
            1440,
            1,
            ("active_energy",),
        ),
        "ex_steps_6h": (
            "Prorated steps over 6 hours.",
            "count",
            360,
            1,
            ("steps",),
        ),
        "ex_steps_12h": (
            "Prorated steps over 12 hours.",
            "count",
            720,
            1,
            ("steps",),
        ),
        "ex_steps_24h": (
            "Prorated steps over 24 hours.",
            "count",
            1440,
            1,
            ("steps",),
        ),
        "ex_duration_24h_min": (
            "Completed workout overlap over 24 hours.",
            "min",
            1440,
            1,
            ("workout",),
        ),
        "ex_rel_kcal_24h": (
            "24-hour energy divided by the train-only median.",
            "ratio",
            1440,
            50,
            ("active_energy",),
        ),
        "ex_roc30_x_kcal_2h": (
            "30-minute glucose rate times recent energy.",
            "mg/dL/min*kcal",
            120,
            2,
            ("glucose", "active_energy"),
        ),
        "hr_mean_60m": (
            "Mean heart rate over 60 minutes.",
            "bpm",
            60,
            1,
            ("heart_rate",),
        ),
        "hr_delta_30m": (
            "Latest heart rate minus the rate 30 minutes earlier.",
            "bpm",
            30,
            2,
            ("heart_rate",),
        ),
        "hr_dev_baseline": (
            "Heart rate minus the train-only mean.",
            "bpm",
            60,
            50,
            ("heart_rate",),
        ),
        "hrv_dev_baseline": (
            "Latest HRV minus the train-only mean.",
            "ms",
            1440,
            50,
            ("hrv",),
        ),
        "hr_age_min": (
            "Age of the latest visible heart-rate sample.",
            "min",
            1440,
            1,
            ("heart_rate",),
        ),
        "hr_coverage_6h": (
            "Share of expected heart-rate samples in 6 hours.",
            "fraction",
            360,
            1,
            ("heart_rate",),
        ),
        "hr_recovery_delta": (
            "Current heart rate minus the rate at workout end.",
            "bpm",
            1440,
            1,
            ("heart_rate", "workout"),
        ),
        "sl_mins_24h": (
            "Asleep overlap minutes. The stored numeric value is ignored.",
            "min",
            1440,
            1,
            ("sleep_category",),
        ),
        "sl_last_completed_min": (
            "Duration of the last completed asleep interval.",
            "min",
            10080,
            1,
            ("sleep_category",),
        ),
        "sl_regularity_7d": (
            "Variation of completed sleep start hours over 7 days.",
            "hours",
            10080,
            3,
            ("sleep_category",),
        ),
        "sl_dev_baseline": (
            "24-hour asleep minutes minus the train-only mean.",
            "min",
            1440,
            50,
            ("sleep_category",),
        ),
        "sl_core_min_24h": (
            "Core-asleep overlap. Missing stages stay missing.",
            "min",
            1440,
            1,
            ("sleep_category",),
        ),
        "sl_deep_min_24h": (
            "Deep-asleep overlap. Missing stages stay missing.",
            "min",
            1440,
            1,
            ("sleep_category",),
        ),
        "sl_rem_min_24h": (
            "REM overlap. Missing stages stay missing.",
            "min",
            1440,
            1,
            ("sleep_category",),
        ),
        "meal_elevation_min": (
            "Ongoing rise after a recorded carb. A missing log stays missing.",
            "min",
            1440,
            2,
            ("glucose", "meals"),
        ),
    }
    return table[name]


def build_registry() -> tuple[FeatureFamily, ...]:
    """Every experimental column, with the metadata the cache key uses."""
    grouped: dict[str, list[FeatureSpec]] = {key: [] for key in _FAMILY_TITLES}
    for name in glucose_names():
        family_id = family_of(name)
        definition, units, lookback, min_obs = _glucose_definition(name)
        grouped[family_id].append(
            _spec(
                name,
                family_id,
                definition,
                lookback=lookback,
                min_obs=min_obs,
                units=units,
                experimental=family_id in {"C", "F"},
            )
        )
    for name in CONTEXT_NAMES:
        if name.startswith("circ_"):
            family_id = "circadian"
        else:
            family_id = "wearable_sleep"
        definition, units, lookback, min_obs, dependencies = (
            _context_definition(name)
        )
        grouped[family_id].append(
            _spec(
                name,
                family_id,
                definition,
                lookback=lookback,
                min_obs=min_obs,
                units=units,
                dependencies=dependencies,
            )
        )
    return tuple(
        FeatureFamily(family_id, _FAMILY_TITLES[family_id], tuple(specs))
        for family_id, specs in grouped.items()
    )


def registry_parameters() -> dict[str, Any]:
    """Prespecified constants. This mapping is part of the cache key."""
    from ml_research.phase19 import parameters as params

    payload: dict[str, Any] = {}
    for name in dir(params):
        if name.startswith("_"):
            continue
        value = getattr(params, name)
        if isinstance(value, (int, float, str, tuple)):
            payload[name] = value
    return payload


def coverage_report(
    matrix: Any, names: list[str] | tuple[str, ...]
) -> tuple[FeatureCoverageReport, ...]:
    import numpy as np

    values = np.asarray(matrix, dtype=np.float64)
    reports = []
    for index, name in enumerate(names):
        column = values[:, index]
        finite = float(np.mean(np.isfinite(column))) if column.size else 0.0
        reports.append(
            FeatureCoverageReport(
                name=name,
                finite_fraction=round(finite, 6),
                missing_fraction=round(1.0 - finite, 6),
                n_rows=int(column.shape[0]),
            )
        )
    return tuple(reports)


def computation_version(code_fingerprint: str) -> FeatureComputationVersion:
    return FeatureComputationVersion(
        registry_version=REGISTRY_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        code_fingerprint=code_fingerprint,
        numerical_precision=PRECISION,
    )
