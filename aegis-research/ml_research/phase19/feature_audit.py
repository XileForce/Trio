"""Active feature inventory for the frozen LightGBM and LSTM contracts.

Coverage numbers are filled by the caller from a feature matrix. This
module holds the definitions. It does not read personal records.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS

LIGHTGBM_NAMES: tuple[str, ...] = (
    "bg_now",
    "cgm_age_sec",
    "bg_delta_5m",
    "bg_delta_15m",
    "bg_roc_5m",
    "bg_roc_15m",
    "bg_accel_15m",
    "bg_mean_30m",
    "bg_std_30m",
    "bg_min_60m",
    "bg_max_60m",
    "bg_mean_3h",
    "bg_std_3h",
    "bg_mean_24h",
    "bg_std_24h",
    "iob_u",
    "insulin_activity_u_min",
    "cob_g",
    "carb_activity_g_min",
    "est_bgi_5m",
    "est_bgi_15m",
    "est_bgi_30m",
    "est_bgi_60m",
    "est_pkpd_delta_15m",
    "est_pkpd_delta_30m",
    "est_pkpd_delta_60m",
    "basal_u_30m",
    "basal_u_2h",
    "basal_u_6h",
    "bolus_u_30m",
    "bolus_u_2h",
    "bolus_u_6h",
    "mins_since_last_bolus",
    "carbs_g_1h",
    "carbs_g_3h",
    "carbs_g_6h",
    "fat_g_3h",
    "protein_g_3h",
    "mins_since_last_carb",
    "hr_latest",
    "hr_mean_30m",
    "hr_mean_2h",
    "active_kcal_30m",
    "active_kcal_2h",
    "steps_1h",
    "steps_3h",
    "workout_active_flag",
    "workout_elapsed_min",
    "workout_kcal_so_far",
    "mins_since_last_workout_end",
    "hrv_latest_ms",
    "rhr_latest_bpm",
    "exercise_mins_30m",
    "sleep_mins_last_24h",
    "hours_since_sleep_end",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_overnight_00_06",
    "is_tz_shift_recent_24h",
    "cgm_count_1h",
    "cgm_count_6h",
    "is_post_gap_warmup",
    "is_anomalous_jump",
    "insulin_coverage_code",
    "watch_worn_flag",
    "sleep_available_flag",
    "manual_high_fat_meal_3h",
    "manual_alcohol_6h",
    "manual_illness_24h",
    "manual_unknown_flag",
)

_GLUCOSE = {
    "bg_now": (
        "Latest glucose with event and available time at or before the "
        "cutoff, inside the 24 hour visible window.",
        "mg/dL",
        "24h",
        "cgm",
    ),
    "cgm_age_sec": (
        "Cutoff minus the event time of bg_now.",
        "seconds",
        "24h",
        "cgm",
    ),
    "bg_delta_5m": (
        "bg_now minus the latest reading at or before cutoff-300s, "
        "accepted only within a 180s tolerance.",
        "mg/dL",
        "5m plus 180s tolerance",
        "cgm",
    ),
    "bg_roc_5m": (
        "bg_delta_5m divided by the nominal 5 minutes, not by the actual gap.",
        "mg/dL per minute",
        "5m plus 180s tolerance",
        "cgm",
    ),
    "bg_delta_15m": (
        "bg_now minus the latest reading at or before cutoff-900s, "
        "accepted only within a 240s tolerance.",
        "mg/dL",
        "15m plus 240s tolerance",
        "cgm",
    ),
    "bg_roc_15m": (
        "bg_delta_15m divided by the nominal 15 minutes.",
        "mg/dL per minute",
        "15m plus 240s tolerance",
        "cgm",
    ),
    "bg_accel_15m": (
        "(bg_now - v15) - (v15 - v30). v30 is the latest reading at or "
        "before cutoff-1800s within a 300s tolerance. This is a second "
        "difference in mg/dL, not a per-minute-squared rate.",
        "mg/dL",
        "30m",
        "cgm",
    ),
    "bg_mean_30m": (
        "Arithmetic mean of visible readings in (cutoff-1800s, cutoff].",
        "mg/dL",
        "30m",
        "cgm",
    ),
    "bg_std_30m": (
        "Population standard deviation of the same 30 minute window.",
        "mg/dL",
        "30m",
        "cgm",
    ),
    "bg_min_60m": (
        "Minimum visible glucose in (cutoff-3600s, cutoff].",
        "mg/dL",
        "60m",
        "cgm",
    ),
    "bg_max_60m": (
        "Maximum visible glucose in (cutoff-3600s, cutoff].",
        "mg/dL",
        "60m",
        "cgm",
    ),
    "bg_mean_3h": (
        "Arithmetic mean of visible readings in (cutoff-10800s, cutoff].",
        "mg/dL",
        "3h",
        "cgm",
    ),
    "bg_std_3h": (
        "Population standard deviation of the 3 hour window.",
        "mg/dL",
        "3h",
        "cgm",
    ),
    "bg_mean_24h": (
        "Arithmetic mean of every visible reading in the 24 hour window. "
        "The window starts at the first visible point, so a short history "
        "does not invent the missing hours.",
        "mg/dL",
        "24h",
        "cgm",
    ),
    "bg_std_24h": (
        "Population standard deviation of that same 24 hour visible slice.",
        "mg/dL",
        "24h",
        "cgm",
    ),
}

_OTHER = {
    'iob_u': (
        (
            'Research PK/PD insulin-on-board estimate. Not native Trio '
            'IOB.'
        ),
        'U',
        'curve',
        'pkpd',
    ),
    'insulin_activity_u_min': (
        'Research PK/PD insulin activity. Not native Trio activity.',
        'U/min',
        'curve',
        'pkpd',
    ),
    'cob_g': (
        'Research PK/PD carbs-on-board estimate. Not native Trio COB.',
        'g',
        'curve',
        'pkpd',
    ),
    'carb_activity_g_min': (
        'Research PK/PD carb activity.',
        'g/min',
        'curve',
        'pkpd',
    ),
    'est_bgi_5m': (
        (
            'Estimated glucose effect of insulin and carbs over 5 '
            'minutes.'
        ),
        'mg/dL',
        '5m',
        'pkpd',
    ),
    'est_bgi_15m': (
        'Estimated glucose effect over 15 minutes.',
        'mg/dL',
        '15m',
        'pkpd',
    ),
    'est_bgi_30m': (
        'Estimated glucose effect over 30 minutes.',
        'mg/dL',
        '30m',
        'pkpd',
    ),
    'est_bgi_60m': (
        'Estimated glucose effect over 60 minutes.',
        'mg/dL',
        '60m',
        'pkpd',
    ),
    'est_pkpd_delta_15m': (
        'Estimated PK/PD glucose change over 15 minutes.',
        'mg/dL',
        '15m',
        'pkpd',
    ),
    'est_pkpd_delta_30m': (
        'Estimated PK/PD glucose change over 30 minutes.',
        'mg/dL',
        '30m',
        'pkpd',
    ),
    'est_pkpd_delta_60m': (
        'Estimated PK/PD glucose change over 60 minutes.',
        'mg/dL',
        '60m',
        'pkpd',
    ),
    'basal_u_30m': (
        (
            'Delivered basal units whose interval overlaps the last 30 '
            'minutes. Missing when the insulin stream is incomplete; a '
            'real zero stays only when coverage says the stream is '
            'complete.'
        ),
        'U',
        '30m',
        'insulin',
    ),
    'basal_u_2h': (
        'Delivered basal units over 2 hours, same missingness rule.',
        'U',
        '2h',
        'insulin',
    ),
    'basal_u_6h': (
        'Delivered basal units over 6 hours, same missingness rule.',
        'U',
        '6h',
        'insulin',
    ),
    'bolus_u_30m': (
        'Delivered bolus units over 30 minutes. Missing is not zero.',
        'U',
        '30m',
        'insulin',
    ),
    'bolus_u_2h': (
        'Delivered bolus units over 2 hours.',
        'U',
        '2h',
        'insulin',
    ),
    'bolus_u_6h': (
        'Delivered bolus units over 6 hours.',
        'U',
        '6h',
        'insulin',
    ),
    'mins_since_last_bolus': (
        'Minutes since the last visible bolus.',
        'minutes',
        'history',
        'insulin',
    ),
    'carbs_g_1h': (
        (
            'Logged carbohydrate grams in 1 hour. Unlogged meals stay '
            'missing after the treatment mask.'
        ),
        'g',
        '1h',
        'meals',
    ),
    'carbs_g_3h': (
        'Logged carbohydrate grams in 3 hours.',
        'g',
        '3h',
        'meals',
    ),
    'carbs_g_6h': (
        'Logged carbohydrate grams in 6 hours.',
        'g',
        '6h',
        'meals',
    ),
    'fat_g_3h': (
        'Logged fat grams in 3 hours.',
        'g',
        '3h',
        'meals',
    ),
    'protein_g_3h': (
        'Logged protein grams in 3 hours.',
        'g',
        '3h',
        'meals',
    ),
    'mins_since_last_carb': (
        (
            'Minutes since the last logged carbohydrate. The unmasked '
            'default 999 is cleared when the meal stream is unlogged.'
        ),
        'minutes',
        'history',
        'meals',
    ),
    'hr_latest': (
        'Latest heart-rate sample at or before the cutoff.',
        'bpm',
        'latest',
        'heart_rate',
    ),
    'hr_mean_30m': (
        'Mean heart rate over 30 minutes.',
        'bpm',
        '30m',
        'heart_rate',
    ),
    'hr_mean_2h': (
        'Mean heart rate over 2 hours.',
        'bpm',
        '2h',
        'heart_rate',
    ),
    'active_kcal_30m': (
        (
            'Active energy overlapping the last 30 minutes, prorated by '
            'time.'
        ),
        'kcal',
        '30m',
        'active_energy',
    ),
    'active_kcal_2h': (
        'Active energy over 2 hours, prorated by time.',
        'kcal',
        '2h',
        'active_energy',
    ),
    'steps_1h': (
        'Step count over 1 hour.',
        'count',
        '1h',
        'steps',
    ),
    'steps_3h': (
        'Step count over 3 hours.',
        'count',
        '3h',
        'steps',
    ),
    'workout_active_flag': (
        (
            '1 when a workout interval covers the cutoff, else 0 when a '
            'workout stream was inspected.'
        ),
        'indicator',
        'at cutoff',
        'workouts',
    ),
    'workout_elapsed_min': (
        'Minutes since the start of a workout that covers the cutoff.',
        'minutes',
        'at cutoff',
        'workouts',
    ),
    'workout_kcal_so_far': (
        'Workout energy prorated to the cutoff.',
        'kcal',
        'at cutoff',
        'workouts',
    ),
    'mins_since_last_workout_end': (
        (
            'Minutes since the last completed workout. A large default '
            'means no completed workout was visible.'
        ),
        'minutes',
        '7d',
        'workouts',
    ),
    'hrv_latest_ms': (
        'Latest HRV SDNN sample at or before the cutoff.',
        'ms',
        'latest',
        'hrv',
    ),
    'rhr_latest_bpm': (
        'Latest resting heart rate at or before the cutoff.',
        'bpm',
        'latest',
        'resting_heart_rate',
    ),
    'exercise_mins_30m': (
        'Apple exercise minutes overlapping the last 30 minutes.',
        'minutes',
        '30m',
        'exercise',
    ),
    'sleep_mins_last_24h': (
        (
            'Minutes of intervals whose category contains Asleep, '
            'overlapping the last 24 hours and clipped at the cutoff. '
            'Awake and InBed are excluded. This does not use the numeric '
            'value column.'
        ),
        'minutes',
        '24h',
        'sleep',
    ),
    'hours_since_sleep_end': (
        (
            'Hours since the end of the last counted asleep interval, '
            'clipped at the cutoff.'
        ),
        'hours',
        '24h to 48h scan',
        'sleep',
    ),
    'local_hour_sin': (
        (
            'Sine of local hour over 24 hours, from the last visible '
            'glucose offset.'
        ),
        'unitless',
        'at cutoff',
        'clock',
    ),
    'local_hour_cos': (
        'Cosine of local hour over 24 hours.',
        'unitless',
        'at cutoff',
        'clock',
    ),
    'dow_sin': (
        'Sine of weekday over 7 days.',
        'unitless',
        'at cutoff',
        'clock',
    ),
    'dow_cos': (
        'Cosine of weekday over 7 days.',
        'unitless',
        'at cutoff',
        'clock',
    ),
    'is_overnight_00_06': (
        '1 when local hour is in [0, 6).',
        'indicator',
        'at cutoff',
        'clock',
    ),
    'is_tz_shift_recent_24h': (
        (
            '1 when a timezone-shift flag is set on a visible glucose in '
            'the 24 hour window.'
        ),
        'indicator',
        '24h',
        'cgm',
    ),
    'cgm_count_1h': (
        'Count of visible glucose readings in the last hour.',
        'count',
        '1h',
        'cgm',
    ),
    'cgm_count_6h': (
        'Count of visible glucose readings in the last 6 hours.',
        'count',
        '6h',
        'cgm',
    ),
    'is_post_gap_warmup': (
        (
            '1 when a long gap falls inside the configured warmup '
            'lookback.'
        ),
        'indicator',
        'warmup window',
        'cgm',
    ),
    'is_anomalous_jump': (
        (
            '1 when the last pair of readings exceeds 5 mg/dL per minute '
            'over a gap of at most 15 minutes.'
        ),
        'indicator',
        '15m',
        'cgm',
    ),
    'insulin_coverage_code': (
        (
            'Discrete code for whether the insulin history is complete '
            'enough to treat a zero as a real zero.'
        ),
        'code',
        'lookback',
        'insulin',
    ),
    'watch_worn_flag': (
        '1 when a recent heart-rate or exercise sample was visible.',
        'indicator',
        'recent',
        'wearables',
    ),
    'sleep_available_flag': (
        (
            '1 when an asleep category overlapped the last 24 hours. The '
            'default 0 means no counted asleep interval, which is '
            'distinct from a NaN stream.'
        ),
        'indicator',
        '24h',
        'sleep',
    ),
    'manual_high_fat_meal_3h': (
        'Manual high-fat tag in the last 3 hours.',
        'logged value',
        '3h',
        'manual',
    ),
    'manual_alcohol_6h': (
        'Manual alcohol tag in the last 6 hours.',
        'logged value',
        '6h',
        'manual',
    ),
    'manual_illness_24h': (
        'Manual illness tag in the last 24 hours.',
        'logged value',
        '24h',
        'manual',
    ),
    'manual_unknown_flag': (
        (
            '1 when no manual tag was visible in the last 24 hours. 0 '
            'when at least one tag was visible.'
        ),
        'indicator',
        '24h',
        'manual',
    ),
}

_LSTM = {
    'glucose': (
        'Binned glucose. Channel 0.',
        'mg/dL',
        '288 steps of 5 minutes',
        'cgm',
    ),
    'glucose_observed': (
        '1 when that bin has a finite glucose.',
        'indicator',
        '288 steps',
        'cgm',
    ),
    'glucose_trend': (
        (
            'Change from the previous observed glucose divided by the '
            'minutes between those observations.'
        ),
        'mg/dL per minute',
        '288 steps',
        'cgm',
    ),
    'minutes_since_last_glucose': (
        'Age of the latest glucose at or before the bin.',
        'minutes',
        '288 steps',
        'cgm',
    ),
    'hr': (
        'Heart rate placed in the bin of its event.',
        'bpm',
        '288 steps',
        'heart_rate',
    ),
    'hr_observed': (
        '1 when hr is finite.',
        'indicator',
        '288 steps',
        'heart_rate',
    ),
    'active_energy': (
        'Active energy prorated into bins from the numeric value.',
        'kcal',
        '288 steps',
        'active_energy',
    ),
    'active_energy_observed': (
        '1 when active_energy is finite.',
        'indicator',
        '288 steps',
        'active_energy',
    ),
    'steps': (
        'Steps prorated into bins from the numeric value.',
        'count',
        '288 steps',
        'steps',
    ),
    'steps_observed': (
        '1 when steps are finite.',
        'indicator',
        '288 steps',
        'steps',
    ),
    'sleep': (
        (
            'Prorated numeric sleep value. Category rows store NaN in '
            'that value, so this channel does not receive asleep minutes.'
        ),
        'stored numeric value, not minutes',
        '288 steps',
        'sleep',
    ),
    'sleep_observed': (
        (
            '1 when the prorated numeric value is finite. A NaN value '
            'keeps this flag at 0.'
        ),
        'indicator',
        '288 steps',
        'sleep',
    ),
    'workout_elapsed_min': (
        'Minutes from workout start while the workout covers the bin.',
        'minutes',
        '288 steps',
        'workouts',
    ),
    'workout_observed': (
        (
            '1 when elapsed minutes or minutes-since-end is finite. A '
            'past workout makes minutes-since-end finite, so this flag is '
            "not 'currently exercising'."
        ),
        'indicator',
        '288 steps',
        'workouts',
    ),
    'tod_sin': (
        'Sine of local time of day.',
        'unitless',
        '288 steps',
        'clock',
    ),
    'tod_cos': (
        'Cosine of local time of day.',
        'unitless',
        '288 steps',
        'clock',
    ),
    'dow_sin': (
        'Sine of weekday.',
        'unitless',
        '288 steps',
        'clock',
    ),
    'dow_cos': (
        'Cosine of weekday.',
        'unitless',
        '288 steps',
        'clock',
    ),
    'circadian_observed': (
        '1 when tod_sin is finite.',
        'indicator',
        '288 steps',
        'clock',
    ),
}


def _entry(
    name: str,
    definition: str,
    units: str,
    lookback: str,
    source: str,
    contract: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "definition": definition,
        "source": source,
        "units": units,
        "lookback": lookback,
        "availability": "point-in-time, available_utc at or before the cutoff",
        "missingness": (
            "NaN when the source has no visible sample. Indicators "
            "use 0 only when that 0 is an explicit inspected state."
        ),
        "historical_coverage": None,
        "distribution": None,
        "active_consumption": contract,
        "cost": "one column" if contract == "lightgbm" else "288 steps",
        "status": "implemented",
    }


def lightgbm_catalog() -> list[dict[str, Any]]:
    """The 72-column contract in stored order."""
    rows = []
    for name in LIGHTGBM_NAMES:
        if name in _GLUCOSE:
            definition, units, lookback, source = _GLUCOSE[name]
        else:
            definition, units, lookback, source = _OTHER[name]
        rows.append(
            _entry(name, definition, units, lookback, source, "lightgbm")
        )
    return rows


def lstm_catalog() -> list[dict[str, Any]]:
    """The 19 contextual channels plus the observation masks already in them."""
    if len(CONTEXTUAL_CHANNELS) != 19:
        raise RuntimeError("LSTM contextual contract is no longer 19 channels.")
    rows = []
    for name in CONTEXTUAL_CHANNELS:
        definition, units, lookback, source = _LSTM[name]
        rows.append(_entry(name, definition, units, lookback, source, "lstm"))
    return rows


def column_coverage(matrix: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Finite fraction and zero fraction. Personal ranges stay out."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError("Coverage matrix does not match the name list.")
    out = {}
    for index, name in enumerate(names):
        column = values[:, index]
        finite = np.isfinite(column)
        n_finite = int(np.sum(finite))
        zeros = 0
        if n_finite:
            zeros = int(np.sum(column[finite] == 0.0))
        fraction = float(n_finite) / float(column.size) if column.size else 0.0
        zero_fraction = float(zeros) / float(n_finite) if n_finite else None
        status = "missing"
        if n_finite and zero_fraction == 1.0:
            status = "constant"
        elif fraction > 0.0:
            status = "actively used"
        out[name] = {
            "finite_fraction": round(fraction, 4),
            "zero_fraction_among_finite": (
                None if zero_fraction is None else round(zero_fraction, 4)
            ),
            "status": status,
        }
    return out


def apply_coverage(
    catalog: list[dict[str, Any]], coverage: dict[str, Any]
) -> list[dict[str, Any]]:
    """Copy coverage onto the catalog. Unknown names are left unchanged."""
    rows = []
    for item in catalog:
        copied = dict(item)
        stats = coverage.get(item["name"])
        if stats is not None:
            copied["historical_coverage"] = stats["finite_fraction"]
            copied["distribution"] = {
                "zero_fraction_among_finite": stats[
                    "zero_fraction_among_finite"
                ]
            }
            copied["status"] = stats["status"]
        rows.append(copied)
    return rows
