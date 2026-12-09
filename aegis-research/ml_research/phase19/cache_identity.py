"""Content-addressed identity for Phase 1.9 feature matrices.

A cache hit requires the registry version, the ordered feature names,
the parameters, the input schema, the availability scenario, the
source fingerprint, the origin identity, the preprocessing code, and
the numerical precision. File existence is not an identity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase19.parameters import PRECISION, REGISTRY_VERSION


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )


def hash_names(names: list[str] | tuple[str, ...]) -> str:
    raw = "\n".join(names).encode("utf-8")
    return _sha256(raw)


def hash_parameters(parameters: dict[str, Any]) -> str:
    return _sha256(_canonical(parameters).encode("utf-8"))


def hash_code(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def hash_array_bytes(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return _sha256(array.tobytes())


def feature_cache_key(
    *,
    registry_version: str,
    feature_names: list[str] | tuple[str, ...],
    parameters: dict[str, Any],
    input_schema: str,
    availability_scenario: str,
    source_fingerprint: str,
    origin_identity: str,
    preprocessing_code: str,
    numerical_precision: str = PRECISION,
) -> str:
    """Digest every field that can change a feature value."""
    if registry_version != REGISTRY_VERSION:
        # Older registries stay addressable; the caller passes the version
        # that actually produced the matrix.
        pass
    if not feature_names:
        raise ValueError("Feature cache identity needs ordered names.")
    body = {
        "registry_version": registry_version,
        "feature_names": list(feature_names),
        "parameters": parameters,
        "input_schema": input_schema,
        "availability_scenario": availability_scenario,
        "source_fingerprint": source_fingerprint,
        "origin_identity": origin_identity,
        "preprocessing_code": preprocessing_code,
        "numerical_precision": numerical_precision,
    }
    return _sha256(_canonical(body).encode("utf-8"))


def preprocessing_code_fingerprint() -> str:
    """Hash the modules that define feature mathematics."""
    root = Path(__file__).resolve().parent
    names = (
        "parameters.py",
        "sleep_fix.py",
        "glucose_math.py",
        "context_math.py",
        "registry.py",
    )
    return hash_code([root / name for name in names])
