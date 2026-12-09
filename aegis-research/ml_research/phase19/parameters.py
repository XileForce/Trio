"""Prespecified Phase 1.9 feature parameters.

These constants are part of the cache identity. Changing one of them
must change the feature-set manifest.
"""

from __future__ import annotations

REGISTRY_VERSION = "phase19_wave2_feature_registry_v1"
PREPROCESSING_VERSION = "phase19_wave2_causal_features_v1"
PRECISION = "float64"
AVAILABILITY_SCENARIO = "causal_cutoff"
STEP_MINUTES = 5

CHANGE_MINUTES = (5, 10, 15, 30, 45, 60, 120)
SMOOTH_MINUTES = (15, 30, 60, 120, 180, 360, 1440)
OLS_MINUTES = (30, 60, 120)
VOL_MINUTES = (30, 60, 180)
MACD_FAST_MIN = 30
MACD_SLOW_MIN = 120
MACD_SIGNAL_MIN = 45
BOLLINGER_K = 2.0
DENOM_EPS = 1e-6
RSI_STEPS = 14
WT_ESA_SPAN = 10
WT_D_SPAN = 10
WT_T_SPAN = 21
WT_SIGNAL_STEPS = 4
HAAR_STEPS = 64
ACF_LAGS = (1, 12)
ENTROPY_EDGES = tuple(float(v) for v in range(-40, 45, 5))
CONTEXT_HOURS = (6, 12, 24)

MIN_OBS_CHANGE = 2
MIN_OBS_OLS = 4
MIN_OBS_SMOOTH = 3
MIN_OBS_STD = 5
MIN_OBS_ACF = 8
MIN_OBS_HOUR = 50
