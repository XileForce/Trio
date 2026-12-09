"""Frozen future evaluation for the phase18 epoch.

The caller supplies a local archive. This module does not export a phone,
does not refit, and does not treat a historical holdout as Gate 1C.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.phase18.freeze import (
    EPOCH_ID,
    FreezeContractError,
    chronos_followup_decision,
)
from ml_research.phase18.restoration import execute_portfolio

MODES = (
    "synthetic_engineering",
    "historical_replay",
    "post_freeze_replay",
    "genuine_prospective",
)


def _parse_freeze_utc(text: str) -> int:
    parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    return int(parsed.timestamp())


def classify_archive(
    manifest: dict[str, Any], archive: dict[str, Any] | None
) -> dict[str, Any]:
    """Pick one of the four modes. An empty future stays pending."""
    boundary = manifest["last_inspected_boundary"]
    last = int(boundary["last_origin_utc"])
    if archive is not None and archive.get("collect_from_phone") is True:
        raise FreezeContractError("Refusing to collect from a phone.")
    if archive is None:
        return _pending(boundary, "no archive was supplied")
    origins = np.asarray(archive.get("origins") or [], dtype=np.int64)
    if origins.size == 0:
        return _pending(boundary, "the archive has no origins")
    weight_class = str(manifest.get("weight_class"))
    synthetic = archive.get("synthetic") is True
    engineering = weight_class == "synthetic_engineering"
    if synthetic or engineering:
        return {
            "mode": "synthetic_engineering",
            "n_origins": int(origins.size),
            "n_post_freeze_cutoffs": 0,
            "prospective_evidence": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c_pass": False,
            "detail": "synthetic engineering verification",
        }
    future = origins[origins > last]
    forecasts = archive.get("forecasts") or []
    prerecorded = _prerecorded_future(forecasts, last, manifest)
    if future.size == 0:
        return {
            "mode": "historical_replay",
            "n_origins": int(origins.size),
            "n_post_freeze_cutoffs": 0,
            "prospective_evidence": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c_pass": False,
            "detail": "every origin is on or before the inspected boundary",
        }
    if prerecorded:
        mode = "genuine_prospective"
        detail = "forecasts were recorded before their outcomes"
    else:
        mode = "post_freeze_replay"
        detail = "new observations replayed through the frozen portfolio"
    return {
        "mode": mode,
        "n_origins": int(origins.size),
        "n_post_freeze_cutoffs": int(future.size),
        "prospective_evidence": (
            "PROSPECTIVE_VALIDATION_PENDING"
            if mode != "genuine_prospective"
            else "PENDING_REVIEW"
        ),
        "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
        "gate_1c_pass": False,
        "detail": detail,
    }


def _pending(boundary: dict[str, Any], detail: str) -> dict[str, Any]:
    del boundary
    return {
        "mode": "genuine_prospective",
        "n_origins": 0,
        "n_post_freeze_cutoffs": 0,
        "prospective_evidence": "PROSPECTIVE_VALIDATION_PENDING",
        "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
        "gate_1c_pass": False,
        "detail": detail,
    }


def _prerecorded_future(
    forecasts: list[dict[str, Any]], last: int, manifest: dict[str, Any]
) -> bool:
    if not forecasts:
        return False
    freeze_at = _parse_freeze_utc(str(manifest["freeze_created_utc"]))
    usable = 0
    for row in forecasts:
        generated = int(row["generated_utc"])
        outcome = row.get("outcome_utc")
        origin = int(row["origin"])
        if origin <= last or generated < freeze_at:
            continue
        if outcome is None or int(outcome) <= generated:
            return False
        usable += 1
    return usable > 0


def evaluate_frozen(
    epoch_dir: str | Path,
    archive_path: str | Path | None = None,
    *,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Score an explicit local archive. No archive stays pending."""
    root = Path(epoch_dir)
    manifest_path = root / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FreezeContractError("Frozen epoch manifest is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("epoch_id") != EPOCH_ID:
        raise FreezeContractError("This evaluator only loads phase18_epoch.")
    archive = None
    if archive_path is not None:
        archive = json.loads(Path(archive_path).read_text(encoding="utf-8"))
        if archive.get("collect_from_phone") is True:
            raise FreezeContractError("Refusing to collect from a phone.")
    status = classify_archive(manifest, archive)
    payload: dict[str, Any] = {
        "epoch_id": EPOCH_ID,
        "weight_class": manifest.get("weight_class"),
        "freeze_created_utc": manifest.get("freeze_created_utc"),
        "code_commit": manifest.get("code_commit"),
        "holdout_origin_sha256": manifest["last_inspected_boundary"].get(
            "holdout_origin_sha256"
        ),
        "refit": False,
        "phone_export": "NOT_PERFORMED",
        "chronos_followup": chronos_followup_decision()["status"],
        **status,
    }
    if archive is None or int(status["n_origins"]) == 0:
        payload["scored"] = False
        return payload
    tables = archive.get("tables")
    if not isinstance(tables, dict):
        raise FreezeContractError("The archive has no local tables.")
    origins = np.asarray(archive["origins"], dtype=np.int64)
    scored = execute_portfolio(
        root, tables, origins, research_root=research_root
    )
    finite = int(np.sum(np.isfinite(scored["point"])))
    payload["scored"] = True
    payload["n_finite_points"] = finite
    payload["n_abstained"] = int(np.sum(scored["abstain"]))
    payload["refit"] = False
    return payload


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate the frozen phase18 portfolio on a local archive."
    )
    parser.add_argument("--epoch", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--research-root", type=Path, default=None)
    args = parser.parse_args()
    result = evaluate_frozen(
        args.epoch, args.archive, research_root=args.research_root
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
