"""Content-fingerprinted atomic causal feature cache under private dirs."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.availability import AvailabilityScenario
from ml_research.config import Phase1Config
from ml_research.features import (
    FEATURE_GROUPS,
    build_feature_matrix,
    select_feature_columns,
)
from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

PREPROCESSING_VERSION = "v3.0"


def compute_tables_fingerprint(
    tables: dict[str, dict[str, list[Any]]],
) -> str:
    """Compute deterministic content + schema SHA-256 across all tables."""
    h = hashlib.sha256()
    for tbl_name in sorted(tables.keys()):
        tbl = tables[tbl_name]
        h.update(f"TABLE:{tbl_name}\n".encode("utf-8"))
        for col_name in sorted(tbl.keys()):
            col = tbl[col_name]
            n_rows = len(col)
            h.update(f"COL:{col_name}:LEN={n_rows}\n".encode("utf-8"))
            if n_rows == 0:
                continue
            if n_rows <= 4096:
                sample = col
            else:
                step = max(1, n_rows // 2048)
                sample = col[::step] + col[-64:]
            # Also hash exact start/end/values summary + full numeric/str digest
            # when feasible (<200k elements) or dense strided + full length.
            if n_rows <= 50000:
                raw = json.dumps(col, default=str).encode("utf-8")
                h.update(hashlib.sha256(raw).digest())
            else:
                # Hash deterministic chunks across the entire column
                chunk = 10000
                for start in range(0, n_rows, chunk):
                    sub = col[start : start + chunk]
                    if isinstance(sub[0], (int, float)) and not isinstance(
                        sub[0], bool
                    ):
                        arr = np.asarray(sub, dtype=np.float64)
                        h.update(arr.tobytes())
                    else:
                        h.update(
                            "|".join(str(x) for x in sub).encode(
                                "utf-8", errors="ignore"
                            )
                        )
                _ = sample
    return h.hexdigest()


def compute_feature_code_version() -> str:
    """Hash actual feature-generation source files for cache invalidation."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in (
        "features.py",
        "pkpd.py",
        "availability.py",
        "insulin_quality.py",
    ):
        p = pkg_dir / fname
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_feature_cache_key(
    data_fingerprint: str,
    config: Phase1Config,
    scenario: AvailabilityScenario,
    enabled_groups: tuple[str, ...] | None,
    cutoffs_utc: np.ndarray,
    code_version: str | None = None,
    baseline_basal_u_hr: float = 0.80,
    isf: float = 50.0,
    csf: float = 4.0,
    preprocessing_version: str = PREPROCESSING_VERSION,
) -> str:
    """Build deterministic SHA-256 cache key across all causal inputs."""
    cut_arr = np.asarray(cutoffs_utc, dtype=np.int64)
    cut_hash = hashlib.sha256(cut_arr.tobytes()).hexdigest()
    payload = {
        "data_fingerprint": data_fingerprint,
        "config": dataclasses.asdict(config),
        "scenario": dataclasses.asdict(scenario),
        "pkpd_fitted": {
            "baseline_basal_u_hr": float(baseline_basal_u_hr),
            "isf": float(isf),
            "csf": float(csf),
        },
        "groups": list(enabled_groups)
        if enabled_groups is not None
        else list(FEATURE_GROUPS),
        "n_cutoffs": int(len(cut_arr)),
        "cutoffs_sha256": cut_hash,
        "code_version": code_version or compute_feature_code_version(),
        "preprocessing_version": preprocessing_version,
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def _atomic_write_npz(target: Path, x_mat: np.ndarray) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, x_mat=x_mat)
    os.replace(tmp, target)


def build_or_load_cached_features(
    cache_dir: str | Path,
    data_fingerprint: str,
    tables: dict[str, dict[str, list[Any]]],
    cutoffs_utc: np.ndarray,
    config: Phase1Config,
    scenario: AvailabilityScenario,
    enabled_groups: tuple[str, ...] | None = None,
    baseline_basal_u_hr: float = 0.80,
    isf: float = 50.0,
    csf: float = 4.0,
    allow_public_synthetic: bool = False,
) -> tuple[np.ndarray, list[str], dict[str, list[int]], bool]:
    """Return (X, feature_names, group_map, cache_hit) with atomic integrity."""
    cdir = assert_private_output_path(
        cache_dir, allow_public_synthetic=allow_public_synthetic
    )
    cdir.mkdir(parents=True, exist_ok=True)

    # Always compute full superset fingerprint when tables are provided;
    # honor caller-passed data_fingerprint in unit tests if needed, while
    # mixing in content digest when tables are non-empty.
    tbl_fp = compute_tables_fingerprint(tables)
    eff_fp = f"{data_fingerprint}:{tbl_fp}"
    code_ver = compute_feature_code_version()

    # Cache the full superset (enabled_groups=None) once per scenario/config,
    # then slice requested columns in memory.
    key = compute_feature_cache_key(
        eff_fp,
        config,
        scenario,
        None,
        cutoffs_utc,
        code_version=code_ver,
        baseline_basal_u_hr=baseline_basal_u_hr,
        isf=isf,
        csf=csf,
    )
    npz_path = cdir / f"features_{key}.npz"
    meta_path = cdir / f"features_{key}.meta.json"

    if npz_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("cache_key") == key and meta.get(
                "npz_sha256"
            ) == sha256_file(npz_path):
                with np.load(npz_path) as data:
                    x_all = data["x_mat"]
                names_all = list(meta["feature_names"])
                grp_all = dict(meta["group_map"])
                if enabled_groups is None:
                    return x_all, names_all, grp_all, True
                x_sub, n_sub, g_sub = select_feature_columns(
                    x_all, names_all, enabled_groups
                )
                return x_sub, n_sub, g_sub, True
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass

    x_all, names_all, grp_all = build_feature_matrix(
        tables,
        cutoffs_utc,
        config,
        baseline_basal_u_hr=baseline_basal_u_hr,
        isf=isf,
        csf=csf,
        enabled_groups=None,
    )
    _atomic_write_npz(npz_path, x_all)
    meta_payload = {
        "cache_key": key,
        "npz_sha256": sha256_file(npz_path),
        "feature_names": names_all,
        "group_map": grp_all,
        "code_version": code_ver,
        "preprocessing_version": PREPROCESSING_VERSION,
    }
    _atomic_write_bytes(
        meta_path, json.dumps(meta_payload, sort_keys=True).encode("utf-8")
    )

    if enabled_groups is None:
        return x_all, names_all, grp_all, False
    x_sub, n_sub, g_sub = select_feature_columns(
        x_all, names_all, enabled_groups
    )
    return x_sub, n_sub, g_sub, False
