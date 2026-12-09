"""Immutable Phase 1.8 selected-portfolio freeze.

The epoch is published by renaming a finished directory into place.
Prior epochs are checked by manifest and content hashes. A matching
file count is not a pass. Personal weights stay under ``models_local``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase17.freeze import hash_tree
from ml_research.phase17.provenance_cache import (
    current_dependency_versions,
    hash_ordered_origins,
)
from ml_research.privacy import assert_private_output_path

EPOCH_ID = "phase18_epoch"
MANIFEST_NAME = "freeze_manifest.json"
FREEZE_VERSION = "phase1.8_v1"
LSTM_FILE_SHA256 = (
    "7da5f40d4bf7b68f3770961463e23c1c984fef03d3a2009066d9b043a84d5d23"
)
SIDECAR_FILE_SHA256 = (
    "c909e82a19206d9bc90a249b1ddf20ffcccab661db18a82b4d839f2f1d2fb86a"
)
SELECTED_COMPLETE_SHA256 = (
    "4bbcd73afaece53c406b52a8af697c2401973011255145ae4c7c90ae858752b4"
)
WAVE3_SHA256 = {
    "portfolio.json": (
        "bce4bf62c7a956f80fbfe2047a5849ca5a95e0d2489966daae28874cafe807b0"
    ),
    "calibration48.json": (
        "420a13948adf67efc8ccd79e356170b78617600299a7651162861f0903e967f9"
    ),
    "eligibility.json": (
        "5d13c8b7a2b001698ae8b833bd97050ad4346789806b0cc4f4fe991989722caf"
    ),
    "horizon_banks.json": (
        "9fa9f91c09842305d22a8ddd166212a0aabc3999b3f25e282571faa7fb31bf1a"
    ),
}
LIGHTGBM_WIDTH = 72
HORIZON = 48
ENSEMBLE_WEIGHTS = (0.5, 0.5)
FULL_RUN = (
    "lightgbm_contextual-history-full-s6-c0-seed42-"
    "lr0p001-wd0p0001-uniform-nodrop-absolute-fit"
)
RECENT_RUN = (
    "lightgbm_contextual-history-recent_60d-s1-c0-seed42-"
    "lr0p001-wd0p0001-uniform-nodrop-absolute-fit"
)
SELECTED_RUN = (
    "lightgbm_contextual-history-full_then_recent_60d-s6-c0-"
    "seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-adapt"
)
LSTM_RUN = (
    "lstm_contextual-history-full_then_recent_60d-s1-c288-"
    "seed42-lr0p001-wd0p0001-uniform-nodrop-absolute-adapt"
)
PRIOR_EPOCHS: tuple[str, ...] = (
    "data_local/freeze/phase15_epoch",
    "data_local/freeze/phase16_epoch",
    "data_local/freeze/phase17_epoch",
    "models_local/frozen_phase1_3",
    "models_local/epochs/phase1_4_selected_research_candidates",
)
MANDATORY_FIELDS: tuple[str, ...] = (
    "epoch_id",
    "freeze_version",
    "freeze_created_utc",
    "code_commit",
    "dependency_versions",
    "prohibited_for_treatment",
    "weight_class",
    "files",
    "external_hashes",
    "config_hashes",
    "identity",
    "calibration",
    "eligibility",
    "feature_schema",
    "normalization",
    "ensemble",
    "provenance",
    "last_inspected_boundary",
    "prospective",
    "prior_epochs",
)


class FreezeContractError(ValueError):
    """The freeze manifest or a restored contract is not usable."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_config_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tree_digest(root: Path) -> str:
    """Hash of relative path plus file digest. Order is sorted."""
    hasher = hashlib.sha256()
    if not root.is_dir():
        return hasher.hexdigest()
    files = sorted(item for item in root.rglob("*") if item.is_file())
    for path in files:
        rel = path.relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(sha256_file(path).encode("ascii"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def _safe_relative(name: str) -> bool:
    text = str(name).replace("\\", "/")
    if not text or text.startswith("/") or ":" in text:
        return False
    if text.startswith("../") or "/../" in text or text == "..":
        return False
    lowered = text.lower()
    if "users/" in lowered or lowered.startswith("users"):
        return False
    return True


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise FreezeContractError(f"{path.name} is not an object.")
    return payload


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _git_root(start: Path) -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=start,
        text=True,
    )
    return Path(out.strip())


def inspect_prior_epoch(
    path: Path, research_root: Path | None = None
) -> dict[str, Any]:
    """Check one epoch by content. File count is recorded, not the rule."""
    if not path.is_dir():
        return {
            "present": False,
            "passed": False,
            "pass_rule": "content_hash",
            "detail": "absent",
            "file_count": 0,
        }
    files = [item for item in path.rglob("*") if item.is_file()]
    digest = tree_digest(path)
    mismatches: list[str] = []
    checked = 0
    manifest_path = path / MANIFEST_NAME
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        listed = manifest.get("files")
        if listed is not None and not isinstance(listed, dict):
            mismatches.append("files")
        elif isinstance(listed, dict):
            for name, expected in listed.items():
                checked += 1
                rel = str(name)
                target = path / rel
                if (
                    not _safe_relative(rel)
                    or not target.is_file()
                    or sha256_file(target) != expected
                ):
                    mismatches.append(rel)
        external = manifest.get("external_hashes")
        if external is not None and not isinstance(external, dict):
            mismatches.append("external_hashes")
        elif isinstance(external, dict) and research_root is not None:
            for name, expected in external.items():
                checked += 1
                rel = str(name)
                target = research_root / rel
                if (
                    not _safe_relative(rel)
                    or not isinstance(expected, str)
                    or not target.is_file()
                    or sha256_file(target) != expected
                ):
                    mismatches.append(rel)
    return {
        "present": True,
        "passed": not mismatches,
        "pass_rule": "content_hash",
        "content_sha256": digest,
        "file_count": len(files),
        "manifest_entries_checked": checked,
        "mismatches": mismatches,
        "file_count_is_not_the_pass_rule": True,
    }


def verify_prior_epochs(research_root: Path) -> dict[str, Any]:
    """Hash the sealed epochs. This does not write into them."""
    report: dict[str, Any] = {}
    failed: list[str] = []
    for relative in PRIOR_EPOCHS:
        inspected = inspect_prior_epoch(research_root / relative, research_root)
        report[relative] = {
            "present": inspected["present"],
            "passed": inspected["passed"],
            "pass_rule": "content_hash",
            "content_sha256": inspected.get("content_sha256"),
            "file_count": inspected["file_count"],
            "manifest_entries_checked": inspected.get(
                "manifest_entries_checked", 0
            ),
            "mismatches": inspected.get("mismatches", []),
        }
        if not inspected["present"] or not inspected["passed"]:
            failed.append(relative)
    return {"epochs": report, "passed": not failed, "failed": failed}


def verify_phase18_manifest(
    epoch_dir: str | Path,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute hashes and refuse an incomplete or unsafe contract."""
    root = Path(epoch_dir)
    path = root / MANIFEST_NAME
    if not path.is_file():
        return {"status": "BLOCKED", "passed": False, "detail": "missing"}
    try:
        manifest = _read_json(path)
    except (OSError, json.JSONDecodeError, FreezeContractError) as exc:
        return {"status": "BLOCKED", "passed": False, "detail": str(exc)}
    missing = [name for name in MANDATORY_FIELDS if name not in manifest]
    mismatches: list[str] = []
    if manifest.get("epoch_id") != EPOCH_ID:
        mismatches.append("epoch_id")
    if manifest.get("prohibited_for_treatment") is not True:
        mismatches.append("prohibited_for_treatment")
    if missing:
        mismatches.extend(f"missing:{name}" for name in missing)
    checked = 0
    listed = manifest.get("files") or {}
    if not isinstance(listed, dict) or not listed:
        mismatches.append("files")
    else:
        for name, digest in listed.items():
            checked += 1
            rel = str(name)
            target = root / rel
            if (
                not _safe_relative(rel)
                or not target.is_file()
                or sha256_file(target) != digest
            ):
                mismatches.append(rel)
    external = manifest.get("external_hashes") or {}
    base = None if research_root is None else Path(research_root)
    if not isinstance(external, dict):
        mismatches.append("external_hashes")
    else:
        for name, digest in external.items():
            checked += 1
            rel = str(name)
            if not _safe_relative(rel):
                mismatches.append(rel)
                continue
            if base is None:
                continue
            target = base / rel
            if not target.is_file() or sha256_file(target) != digest:
                mismatches.append(rel)
    try:
        _check_identity(root, manifest)
    except FreezeContractError as exc:
        mismatches.append(str(exc))
    passed = not mismatches and checked > 0
    return {
        "status": "PASS" if passed else "BLOCKED",
        "passed": passed,
        "checked": checked,
        "mismatches": mismatches,
        "weight_class": manifest.get("weight_class"),
    }


def _check_identity(epoch_dir: Path, manifest: dict[str, Any]) -> None:
    identity_name = str(manifest.get("identity") or "")
    if not _safe_relative(identity_name):
        raise FreezeContractError("identity path")
    identity = _read_json(epoch_dir / identity_name)
    weight_class = str(manifest.get("weight_class"))
    if identity.get("weight_class") != weight_class:
        raise FreezeContractError("weight_class mismatch")
    if weight_class not in {
        "actual_personalized",
        "synthetic_engineering",
    }:
        raise FreezeContractError("unknown weight_class")
    horizon = int(identity["horizon"])
    calibration = _read_json(epoch_dir / str(manifest["calibration"]))
    offsets = calibration.get("offsets")
    pads = calibration.get("floor_pads")
    if not isinstance(offsets, list) or len(offsets) != horizon:
        raise FreezeContractError("offsets")
    if not isinstance(pads, list) or len(pads) != horizon:
        raise FreezeContractError("floor_pads")
    if calibration.get("holdout_used_for_fit") is True:
        raise FreezeContractError("calibration refit flag")
    eligibility = _read_json(epoch_dir / str(manifest["eligibility"]))
    if eligibility.get("missing_insulin_is_not_zero") is not True:
        raise FreezeContractError("missing insulin contract")
    if eligibility.get("live_alerts") is True:
        raise FreezeContractError("live alerts")
    if eligibility.get("historical_holdout_is_prospective") is True:
        raise FreezeContractError("holdout labeled prospective")
    schema = _read_json(epoch_dir / str(manifest["feature_schema"]))
    names = schema.get("names")
    if not isinstance(names, list) or not names:
        raise FreezeContractError("feature schema")
    if weight_class == "actual_personalized":
        _check_actual(epoch_dir, manifest, identity, names)
    else:
        if identity.get("distinguished_from_personalized") is not True:
            raise FreezeContractError("synthetic epoch is not distinguished")


def _check_actual(
    epoch_dir: Path,
    manifest: dict[str, Any],
    identity: dict[str, Any],
    names: list[Any],
) -> None:
    if len(names) != LIGHTGBM_WIDTH:
        raise FreezeContractError("feature width")
    weights = identity.get("ensemble", {}).get("weights")
    if [float(item) for item in weights] != [0.5, 0.5]:
        raise FreezeContractError("ensemble weights")
    if int(identity["horizon"]) != HORIZON:
        raise FreezeContractError("horizon")
    lstm = identity["lstm"]
    if int(lstm["context_length"]) != 288:
        raise FreezeContractError("lstm context")
    checkpoint = epoch_dir / str(lstm["checkpoint"])
    if sha256_file(checkpoint) != LSTM_FILE_SHA256:
        raise FreezeContractError("lstm file hash")
    sidecar = _read_json(epoch_dir / str(lstm["sidecar"]))
    if list(sidecar.get("names") or []) != list(names_from_contract()):
        raise FreezeContractError("lstm channel schema")
    if sidecar.get("weight_sha256") != lstm.get("state_sha256"):
        raise FreezeContractError("lstm state hash")
    normalization = _read_json(epoch_dir / str(manifest["normalization"]))
    if normalization.get("refit") is True:
        raise FreezeContractError("normalization refit")
    if normalization.get("target_center") != sidecar.get("target_center"):
        raise FreezeContractError("target center")
    group = identity["executable_lightgbm"]
    relative = identity["lightgbm_groups"][group]["relative_dir"]
    probe = epoch_dir / relative / "independent_step_00.txt"
    if not probe.is_file():
        raise FreezeContractError("lightgbm booster missing")
    import lightgbm as lgb

    text = probe.read_text(encoding="utf-8")
    width = int(lgb.Booster(model_str=text).num_feature())
    if width != len(names):
        raise FreezeContractError("booster width")
    prospective = manifest.get("prospective") or {}
    if prospective.get("gate_1c_pass") is True:
        raise FreezeContractError("gate 1c marked pass")
    if manifest.get("phone_export") != "NOT_PERFORMED":
        raise FreezeContractError("phone export")


def names_from_contract() -> tuple[str, ...]:
    from ml_research.phase17.sequence_contract import CONTEXTUAL_CHANNELS

    return CONTEXTUAL_CHANNELS


def seal_epoch(
    dest: Path,
    manifest_body: dict[str, Any],
    blobs: dict[str, bytes],
    *,
    allow_public_synthetic: bool = False,
) -> dict[str, Any]:
    """Write blobs, then the manifest. A second seal of ``dest`` raises."""
    if allow_public_synthetic:
        root = Path(dest)
    else:
        root = assert_private_output_path(dest)
    if (root / MANIFEST_NAME).exists():
        raise FileExistsError(f"Freeze epoch already exists: {root}")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"Refusing to reuse a non-empty directory: {root}"
        )
    root.mkdir(parents=True, exist_ok=True)
    for rel, payload in blobs.items():
        if not _safe_relative(rel):
            raise FreezeContractError(f"Unsafe blob path: {rel}")
        _atomic_bytes(root / rel, payload)
    files = hash_tree(root)
    body = _jsonable(dict(manifest_body))
    body["files"] = files
    body["epoch_id"] = EPOCH_ID
    body["prohibited_for_treatment"] = True
    _atomic_text(root / MANIFEST_NAME, json.dumps(body, indent=2))
    return body


def _copy_tree_files(src: Path, dest: Path) -> None:
    for path in sorted(item for item in src.iterdir() if item.is_file()):
        _atomic_bytes(dest / path.name, path.read_bytes())


def _booster_dir(run_dir: Path) -> Path:
    models = run_dir / "models"
    missing = [
        models / f"independent_step_{step:02d}.txt"
        for step in range(HORIZON)
        if not (models / f"independent_step_{step:02d}.txt").is_file()
    ]
    if missing:
        raise FreezeContractError(
            f"{run_dir.name} is missing {len(missing)} independent boosters."
        )
    return models


def _prediction_gap(
    features: np.ndarray, pred: np.ndarray, models: Path
) -> float:
    import lightgbm as lgb

    index = np.linspace(0, features.shape[0] - 1, 32, dtype=np.int64)
    block = np.asarray(features[index], dtype=np.float32)
    out = np.empty((len(index), HORIZON), dtype=np.float64)
    for step in range(HORIZON):
        text = (models / f"independent_step_{step:02d}.txt").read_text(
            encoding="utf-8"
        )
        out[:, step] = lgb.Booster(model_str=text).predict(block)
    stored = np.asarray(pred[index], dtype=np.float64)
    ok = np.isfinite(out) & np.isfinite(stored)
    if not np.any(ok):
        raise FreezeContractError("Stored prediction probe was empty.")
    return float(np.max(np.abs(out[ok] - stored[ok])))


def _boundary(research_root: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    from ml_research.phase16.screen_data import candidate_origins
    from ml_research.phase18.cohorts import cohort_from_origins

    column = pq.read_table(
        research_root / "data_local" / "processed" / "cgm.parquet",
        columns=["event_utc"],
    )
    events = np.asarray(column.column("event_utc").to_numpy(), dtype=np.int64)
    origins = candidate_origins(
        events, context_length=288, horizon=HORIZON, stride=1
    )
    cohort = cohort_from_origins(origins)
    hold = origins[cohort.holdout_rows]
    if int(hold.size) != 77838:
        raise FreezeContractError(
            f"Holdout origin count is {hold.size}, not 77838."
        )
    last = int(hold[-1])
    return {
        "protocol": "previously_inspected_development",
        "grid": "stride1_chronological_holdout",
        "n_parent_origins": int(origins.size),
        "n_holdout_origins": int(hold.size),
        "holdout_origin_sha256": hash_ordered_origins(hold),
        "last_origin_utc": last,
        "last_origin_sha256": hashlib.sha256(
            np.asarray([last], dtype=np.int64).tobytes()
        ).hexdigest(),
        "personal_timestamp_stays_in_this_private_manifest": True,
    }


def _sanitize_portfolio(payload: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    for component in out.get("components", []):
        run_id = str(component.get("run_id") or "")
        if "run_dir" in component:
            component["run_dir"] = f"models_local/phase18_wave2/runs/{run_id}"
        if "checkpoint" in component:
            component["checkpoint"] = (
                f"models_local/phase18_wave2/runs/{run_id}/model.pt"
            )
    return out


def publish_actual_epoch(research_root: str | Path) -> dict[str, Any]:
    """Copy the retained artifacts into ``models_local/phase18_epoch``."""
    root = Path(research_root)
    prior = verify_prior_epochs(root)
    if not prior["passed"]:
        raise FreezeContractError(
            "Prior epoch content check failed: " + ", ".join(prior["failed"])
        )
    final = assert_private_output_path(root / "models_local" / EPOCH_ID)
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite {final}")
    runs = root / "models_local" / "phase18_wave2" / "runs"
    full_dir = runs / FULL_RUN
    recent_dir = runs / RECENT_RUN
    selected_dir = runs / SELECTED_RUN
    lstm_dir = runs / LSTM_RUN
    for digest, path in (
        (SELECTED_COMPLETE_SHA256, selected_dir / "complete.json"),
        (LSTM_FILE_SHA256, lstm_dir / "model.pt"),
        (SIDECAR_FILE_SHA256, lstm_dir / "model.sidecar.json"),
    ):
        if sha256_file(path) != digest:
            raise FreezeContractError(f"Unexpected hash for {path.name}")
    wave3 = root / "models_local" / "phase18_wave3"
    for name, digest in WAVE3_SHA256.items():
        if sha256_file(wave3 / name) != digest:
            raise FreezeContractError(f"Unexpected hash for {name}")
    full_models = _booster_dir(full_dir)
    recent_models = _booster_dir(recent_dir)
    features = np.load(
        root / "data_local/cache/phase18_wave2/lightgbm/contextual.npy",
        mmap_mode="r",
    )
    full_gap = _prediction_gap(
        features,
        np.load(full_dir / "union_pred.npy", mmap_mode="r"),
        full_models,
    )
    recent_gap = _prediction_gap(
        features,
        np.load(recent_dir / "union_pred.npy", mmap_mode="r"),
        recent_models,
    )
    feature_meta = _read_json(
        root / "data_local/cache/phase18_wave2/lightgbm/features.json"
    )
    names = list(feature_meta["names"]["contextual"])
    if names != list(feature_meta["names"]["contextual"]) or len(names) != 72:
        raise FreezeContractError("Contextual feature schema is not 72 names.")
    sidecar = _read_json(lstm_dir / "model.sidecar.json")
    if list(sidecar["names"]) != list(names_from_contract()):
        raise FreezeContractError("LSTM sidecar channels drifted.")
    boundary = _boundary(root)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=_git_root(root),
        text=True,
    ).strip()
    versions = current_dependency_versions()
    identity = {
        "weight_class": "actual_personalized",
        "horizon": HORIZON,
        "executable_lightgbm": "independent_full_s6",
        "lightgbm_groups": {
            "independent_full_s6": {
                "relative_dir": "lightgbm/independent_full_s6",
                "role": "executable_member",
                "source_run": FULL_RUN,
            },
            "independent_recent_60d_s1": {
                "relative_dir": "lightgbm/independent_recent_60d_s1",
                "role": "frozen_component_not_blended",
                "source_run": RECENT_RUN,
            },
        },
        "scored_blend": {
            "run": SELECTED_RUN,
            "regenerable_from_persisted_trees": False,
            "reason": (
                "Wave 2 persisted independent-horizon boosters and the "
                "ensemble prediction array. Conditioned trees, residual "
                "trees, and per-horizon blend coefficients were not written."
            ),
            "independent_vs_stored_ensemble_max_abs_mgdl": {
                "full_s6": round(full_gap, 6),
                "recent_60d_s1": round(recent_gap, 6),
                "probe_rows": 32,
            },
        },
        "lstm": {
            "checkpoint": "lstm/model.pt",
            "sidecar": "lstm/model.sidecar.json",
            "file_sha256": LSTM_FILE_SHA256,
            "sidecar_sha256": SIDECAR_FILE_SHA256,
            "state_sha256": sidecar["weight_sha256"],
            "context_length": 288,
            "contract": "contextual",
        },
        "ensemble": {
            "components": ["lightgbm", "lstm"],
            "weights": [0.5, 0.5],
            "scheme": "equal",
            "lightgbm_group": "independent_full_s6",
            "refit": False,
            "weight_source": "wave3_portfolio_fixed_equal",
        },
        "preprocessing": {
            "lightgbm": "phase18_masked_feature_matrix_v1",
            "lstm": "phase17_sequence_v1",
            "normalization": "frozen_sidecar_channel_stats",
            "refit": False,
        },
    }
    normalization = {
        "channel_stats": sidecar["channel_stats"],
        "target_center": sidecar["target_center"],
        "target_scale": sidecar["target_scale"],
        "names": sidecar["names"],
        "refit": False,
    }
    schema = {
        "names": names,
        "contract": "contextual_lightgbm",
        "width": len(names),
    }
    portfolio = _sanitize_portfolio(_read_json(wave3 / "portfolio.json"))
    blobs: dict[str, bytes] = {
        "portfolio_identity.json": json.dumps(identity, indent=2).encode(),
        "feature_schema.json": json.dumps(schema, indent=2).encode(),
        "normalization.json": json.dumps(normalization, indent=2).encode(),
        "portfolio.json": json.dumps(portfolio, indent=2).encode(),
        "calibration48.json": (wave3 / "calibration48.json").read_bytes(),
        "eligibility.json": (wave3 / "eligibility.json").read_bytes(),
        "horizon_banks.json": (wave3 / "horizon_banks.json").read_bytes(),
        "lightgbm/selected_blend/complete.json": (
            selected_dir / "complete.json"
        ).read_bytes(),
        "lstm/model.pt": (lstm_dir / "model.pt").read_bytes(),
        "lstm/model.sidecar.json": (
            lstm_dir / "model.sidecar.json"
        ).read_bytes(),
    }
    for label, models in (
        ("independent_full_s6", full_models),
        ("independent_recent_60d_s1", recent_models),
    ):
        for path in sorted(models.glob("independent_step_*.txt")):
            blobs[f"lightgbm/{label}/{path.name}"] = path.read_bytes()
    external: dict[str, str] = {}
    external_sources = {
        f"models_local/phase18_wave2/runs/{SELECTED_RUN}/complete.json": (
            selected_dir / "complete.json"
        ),
        f"models_local/phase18_wave2/runs/{LSTM_RUN}/model.pt": (
            lstm_dir / "model.pt"
        ),
        f"models_local/phase18_wave2/runs/{LSTM_RUN}/model.sidecar.json": (
            lstm_dir / "model.sidecar.json"
        ),
        f"models_local/phase18_wave2/runs/{FULL_RUN}/union_pred.npy": (
            full_dir / "union_pred.npy"
        ),
        f"models_local/phase18_wave2/runs/{RECENT_RUN}/union_pred.npy": (
            recent_dir / "union_pred.npy"
        ),
    }
    for name in WAVE3_SHA256:
        external_sources[f"models_local/phase18_wave3/{name}"] = wave3 / name
    for rel, path in external_sources.items():
        external[rel] = sha256_file(path)
    manifest_body = {
        "freeze_version": FREEZE_VERSION,
        "freeze_created_utc": created,
        "code_commit": commit,
        "dependency_versions": versions,
        "weight_class": "actual_personalized",
        "external_hashes": external,
        "config_hashes": {
            "identity": canonical_config_hash(identity),
            "feature_schema": canonical_config_hash(schema),
            "normalization": canonical_config_hash(
                {
                    "target_center": normalization["target_center"],
                    "target_scale": normalization["target_scale"],
                    "n_stats": len(normalization["channel_stats"]),
                }
            ),
            "ensemble": canonical_config_hash(identity["ensemble"]),
        },
        "identity": "portfolio_identity.json",
        "calibration": "calibration48.json",
        "eligibility": "eligibility.json",
        "feature_schema": "feature_schema.json",
        "normalization": "normalization.json",
        "ensemble": identity["ensemble"],
        "provenance": {
            "lightgbm_preprocessing": "phase18_masked_feature_matrix_v1",
            "lstm_preprocessing": "phase17_sequence_v1",
            "selected_run": SELECTED_RUN,
            "lstm_run": LSTM_RUN,
            "data_boundary_protocol": boundary["protocol"],
        },
        "last_inspected_boundary": boundary,
        "prospective": {
            "synthetic_engineering": "SEPARATE_PUBLIC_CI",
            "historical_replay": "AVAILABLE",
            "post_freeze_replay": "READY_WHEN_ARCHIVE_SUPPLIED",
            "genuine_prospective": "PROSPECTIVE_VALIDATION_PENDING",
            "n_post_freeze_cutoffs": 0,
            "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c_pass": False,
        },
        "prior_epochs": {
            name: {
                "content_sha256": item["content_sha256"],
                "file_count": item["file_count"],
            }
            for name, item in prior["epochs"].items()
        },
        "phone_export": "NOT_PERFORMED",
        "historical_holdout_is_not_prospective": True,
    }
    staging = root / "models_local" / f".{EPOCH_ID}.{os.getpid()}.partial"
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")
    try:
        sealed = seal_epoch(staging, manifest_body, blobs)
        os.replace(staging, final)
    except Exception:
        if staging.exists() and not final.exists():
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
        raise
    checked = verify_phase18_manifest(final, root)
    if not checked["passed"]:
        raise FreezeContractError(
            "Sealed epoch failed verification: "
            + ", ".join(checked["mismatches"])
        )
    again = verify_prior_epochs(root)
    if not again["passed"]:
        raise FreezeContractError("Publishing changed a prior epoch.")
    for name, item in again["epochs"].items():
        if item["content_sha256"] != prior["epochs"][name]["content_sha256"]:
            raise FreezeContractError(f"Prior epoch digest changed: {name}")
    manifest_sha = sha256_file(final / MANIFEST_NAME)
    return {
        "epoch": str(final),
        "manifest_sha256": manifest_sha,
        "freeze_created_utc": created,
        "code_commit": commit,
        "verification": checked,
        "prior_epochs_unchanged": True,
        "full_gap_mgdl": full_gap,
        "recent_gap_mgdl": recent_gap,
        "holdout_origin_sha256": boundary["holdout_origin_sha256"],
        "n_holdout_origins": boundary["n_holdout_origins"],
        "sealed_file_count": len(sealed["files"]),
    }


def chronos_followup_decision() -> dict[str, str]:
    """Section 11. This does not open a Chronos cache or train."""
    return {
        "status": "DEFERRED",
        "chronos3_finetune": "NOT_ATTEMPTED",
        "artifacts": "UNTOUCHED",
        "reason": (
            "A fixed-compute versus longer-optimization versus 14-day "
            "LoRA versus zero-shot comparison does not fit a 5 to 10 "
            "minute budget after the freeze, restoration, merge, and "
            "acceptance gates. Phase 1.7 already measured that ladder. "
            "Section 11 says not to block completion on Chronos."
        ),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    result = publish_actual_epoch(root)
    print(f"manifest_sha256={result['manifest_sha256']}")
    print(f"freeze_created_utc={result['freeze_created_utc']}")
    print(f"code_commit={result['code_commit']}")
    print(f"full_gap_mgdl={result['full_gap_mgdl']}")
    print(f"recent_gap_mgdl={result['recent_gap_mgdl']}")
    print(f"files={result['sealed_file_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
