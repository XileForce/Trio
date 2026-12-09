"""What the older prediction loaders bind, and what they do not.

The phase 1.10 cache does not rewrite those files. A legacy array without
a strict manifest stays unverified.
"""

from __future__ import annotations

from typing import Any

LEGACY_CACHE_AUDIT: tuple[dict[str, Any], ...] = (
    {
        "consumer": "phase19.cache_identity.feature_cache_key",
        "role": "feature_matrix",
        "binds_ordered_names": True,
        "binds_prediction_quantiles": False,
        "missing_checksum_invalid": False,
        "notes": "Feature identity only. It is not a forecast bundle.",
    },
    {
        "consumer": "phase19.wave3._cached_array",
        "role": "prediction_array",
        "binds_model_identity": False,
        "binds_ordered_origins": False,
        "binds_quantile_pair": False,
        "missing_checksum_invalid": False,
        "notes": "Shape match. A missing sidecar is still reused.",
    },
    {
        "consumer": "phase19.wave3._cached_neural",
        "role": "median_and_quantiles",
        "binds_model_identity": False,
        "atomic_bundle": False,
        "missing_checksum_invalid": False,
        "notes": "Quantiles are written before the median.",
    },
    {
        "consumer": "phase19.wave3._load_checked",
        "role": "array_load",
        "missing_checksum_invalid": False,
        "notes": "Checksum is checked only when the sidecar is non-empty.",
    },
    {
        "consumer": "phase19.wave3._cached_lstm",
        "role": "baseline_lstm",
        "binds_ordered_origins": True,
        "binds_architecture": False,
        "binds_normalization": False,
        "binds_dependency_versions": False,
        "missing_checksum_invalid": True,
        "notes": "Origin hash, length, and file checksum only.",
    },
    {
        "consumer": "phase17.provenance_cache",
        "role": "array",
        "binds_ordered_origins": True,
        "binds_preprocessing": True,
        "atomic_bundle": False,
        "notes": "One array. Median and quantiles are separate.",
    },
    {
        "consumer": "phase18.cache_contract.load_exact_array",
        "role": "array",
        "missing_checksum_invalid": True,
        "atomic_bundle": False,
        "notes": "Exact key and checksum. Not a median-plus-quantile bundle.",
    },
)


def gaps(consumer: str) -> dict[str, Any]:
    for row in LEGACY_CACHE_AUDIT:
        if row["consumer"] == consumer:
            return row
    raise KeyError(consumer)
