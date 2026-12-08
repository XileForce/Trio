"""Cross-language archive timing and fixture identity.

The contract bytes are the git blobs. A Windows checkout with
``core.autocrlf=true`` may expand an LF blob to CRLF on disk, so the
published SHA-256 is checked on the index payload. The two working
copies must still be byte-identical to each other.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from ml_research.phase16.archive import (
    BYTE_INTEGRITY_CAVEAT,
    assess_archive_chronology,
    chronology_violation,
    completed_outcomes,
    counts_as_completed_evidence,
    declared_curve_points,
    model_version_key,
    prospective_pair_allowed,
    resolve_trajectory_timestamps,
)

REPO = Path(__file__).resolve().parents[2]
RESEARCH = REPO / "aegis-research" / "tests" / "fixtures"
SWIFT = REPO / "aegis-observational" / "Tests" / "Fixtures"
TIMING_NAME = "archive_timing_parity_fixtures_v1.json"

# Git-blob SHA-256 values. Synthetic is the CRLF payload Swift stores.
SHARED_BLOBS = {
    "lightweight_golden_fixtures_v1.json": (
        "a6d59cad2a7f2385cd09b9e517229574821e3f19f0bafef1b3d31ed04f02980d"
    ),
    "lightweight_malformed_fixtures_v1.json": (
        "9ca80d22347e29232baff1bd7d5e83fe4fc5861560dc7248a686946f7e3cee29"
    ),
    "lightweight_fixtures_manifest_v1.json": (
        "aa1363a6e7e0942a30c2572d5c932b67f9eb75b84a09a112bc7a5c543d60e68a"
    ),
    "synthetic_archive_v1.json": (
        "2e04260e2d0fcbee16df3220d9f3233d72ef4602fcedb64a581d24c7c68ae8a4"
    ),
    TIMING_NAME: (
        "cf6f2654c0dc2bfe52a7e2a83e7bb488bc12257ff6ea2022519a6447a840f265"
    ),
}

CASE_ORDER = (
    "origin_inclusive",
    "future_only",
    "irregular_native_timestamps",
    "unknown_timing",
    "partial_native_trajectories",
    "missing_outcomes",
    "explicit_timestamp_arrays",
)


def _blob(name: str, root: Path) -> bytes:
    relative = root.relative_to(REPO).as_posix() + "/" + name
    return subprocess.check_output(
        ["git", "-C", str(REPO), "cat-file", "blob", f":{relative}"]
    )


def _case(bundle: dict, name: str) -> dict:
    return next(item for item in bundle["cases"] if item["name"] == name)


def _forecast(**overrides: object) -> dict:
    forecast = {
        "model_id": "synthetic",
        "origin_timestamp_utc": "2024-01-01T00:00:00Z",
        "generated_at_utc": "2024-01-01T00:00:00Z",
        "point_mg_dl": [100.0],
        "quantiles": {"0.05": [90.0], "0.95": [110.0]},
        "evaluation_mode": "historical_replay",
    }
    forecast.update(overrides)
    return forecast


def _archive() -> dict:
    return {
        "records": [
            {
                "record_id": "record",
                "origin_timestamp_utc": "2024-01-01T00:00:00Z",
                "availability_timestamp_utc": "2024-01-01T00:00:00Z",
                "native_forecasts": [],
                "experimental_forecasts": [_forecast()],
            }
        ],
        "matured_outcomes": [
            {
                "outcome_id": "outcome",
                "record_id": "record",
                "linked_at_utc": "2024-01-01T01:00:00Z",
                "maturity_status": "matured",
                "revision_number": 1,
                "recorded_at_utc": "2024-01-01T01:00:00Z",
                "retracted": False,
                "observations": [
                    {
                        "timestamp_utc": "2024-01-01T00:30:00Z",
                        "value_mg_dl": 100,
                        "status": "ok",
                    }
                ],
            }
        ],
    }


def test_shared_fixture_blobs_match_across_languages() -> None:
    for name, digest in SHARED_BLOBS.items():
        research = (RESEARCH / name).read_bytes()
        swift = (SWIFT / name).read_bytes()
        assert research == swift
        research_blob = _blob(name, RESEARCH)
        swift_blob = _blob(name, SWIFT)
        assert research_blob == swift_blob
        assert hashlib.sha256(research_blob).hexdigest() == digest


def test_timing_fixture_matches_swift_semantics() -> None:
    payload = (RESEARCH / TIMING_NAME).read_bytes()
    assert payload == (SWIFT / TIMING_NAME).read_bytes()
    bundle = json.loads(payload)
    assert bundle["schema_version"] == "aegis.archive_timing_parity.v1"
    assert [item["name"] for item in bundle["cases"]] == list(CASE_ORDER)

    inclusive = _case(bundle, "origin_inclusive")
    inclusive_stamps = resolve_trajectory_timestamps(inclusive["timing"])
    assert inclusive_stamps == inclusive["expected_timestamps_utc"]
    assert inclusive_stamps[0] == "2026-12-08T12:00:00Z"
    assert inclusive_stamps[-1] == "2026-12-08T15:55:00Z"
    assert inclusive["score_horizon_errors"] is True

    future = _case(bundle, "future_only")
    future_stamps = resolve_trajectory_timestamps(future["timing"])
    assert future_stamps == future["expected_timestamps_utc"]
    assert future_stamps[0] == "2026-12-08T12:05:00Z"
    assert future_stamps[-1] == "2026-12-08T16:00:00Z"
    assert "2026-12-08T12:00:00Z" not in future_stamps
    assert len(future_stamps) == 48
    assert future["score_horizon_errors"] is True
    mismatched = dict(future["timing"])
    mismatched["first_predicted_utc"] = "2026-12-08T12:00:00Z"
    assert resolve_trajectory_timestamps(mismatched) is None

    irregular = _case(bundle, "irregular_native_timestamps")
    irregular_stamps = resolve_trajectory_timestamps(irregular["timing"])
    assert irregular_stamps == irregular["expected_timestamps_utc"]
    assert irregular["score_horizon_errors"] is True

    unknown = _case(bundle, "unknown_timing")
    assert resolve_trajectory_timestamps(unknown["timing"]) is None
    assert unknown["expected_timestamps_utc"] == []
    assert unknown["score_horizon_errors"] is False

    partial = _case(bundle, "partial_native_trajectories")
    partial_stamps = resolve_trajectory_timestamps(partial["timing"])
    assert partial_stamps == partial["expected_timestamps_utc"]
    assert partial_stamps[0] == "2026-12-08T12:05:00Z"
    counts = {
        item["scenario"]: declared_curve_points(item)
        for item in partial["scenarios"]
    }
    assert counts == {"IOB": 48, "COB": 48, "UAM": 0, "ZT": 10}

    missing = _case(bundle, "missing_outcomes")
    for item in missing["outcomes"]:
        included = counts_as_completed_evidence(item["maturity_status"])
        assert included is item["include_in_completed_evidence"]
    synthesized = {
        "matured_outcomes": [
            {
                "outcome_id": item["outcome_id"],
                "record_id": "record",
                "maturity_status": item["maturity_status"],
                "linked_at_utc": "2026-12-08T18:00:00Z",
                "observations": [],
                "retracted": False,
            }
            for item in missing["outcomes"]
        ]
    }
    winners = completed_outcomes(synthesized)
    assert [item["outcome_id"] for item in winners] == ["matured-outcome"]

    explicit = _case(bundle, "explicit_timestamp_arrays")
    native = resolve_trajectory_timestamps(explicit["native_timing"])
    experimental = resolve_trajectory_timestamps(
        explicit["experimental_timing"]
    )
    assert native == explicit["expected_timestamps_utc"]
    assert experimental == native
    assert explicit["score_horizon_errors"] is True


def test_archive_chronology_revision_and_dedup() -> None:
    clean = _archive()
    report = assess_archive_chronology(clean)
    assert chronology_violation(clean) is None
    assert report["byte_integrity_caveat"] == BYTE_INTEGRITY_CAVEAT
    assert report["findings"][-1]["code"] == "byte_integrity_only"

    late = _archive()
    late["records"][0]["availability_timestamp_utc"] = "2024-01-01T00:00:02Z"
    assert chronology_violation(late) == "data_availability_after_origin"

    prospective = _forecast(
        evaluation_mode="prospective_live_shadow",
        generated_at_utc="2024-01-01T00:40:00Z",
    )
    blocked = prospective_pair_allowed(
        prospective, "2024-01-01T00:30:00Z"
    )
    assert blocked is False
    historical = dict(prospective)
    historical["evaluation_mode"] = "historical_replay"
    allowed = prospective_pair_allowed(
        historical, "2024-01-01T00:30:00Z"
    )
    assert allowed is True

    revised = _archive()
    revised["matured_outcomes"][0]["revision_number"] = 2
    revised["matured_outcomes"][0]["observations"].append(
        {
            "timestamp_utc": "2024-01-01T00:30:00Z",
            "value_mg_dl": 100,
            "status": "ok",
        }
    )
    revised["matured_outcomes"].append(
        {
            "outcome_id": "older",
            "record_id": "record",
            "linked_at_utc": "2024-01-01T03:00:00Z",
            "maturity_status": "matured",
            "revision_number": 1,
            "observations": [
                {
                    "timestamp_utc": "2024-01-01T00:30:00Z",
                    "value_mg_dl": 50,
                    "status": "ok",
                }
            ],
        }
    )
    winner = completed_outcomes(revised)
    assert [item["outcome_id"] for item in winner] == ["outcome"]
    assert len(winner[0]["observations"]) == 1

    tied = _archive()
    tied["matured_outcomes"].append(
        {
            "outcome_id": "outcome-z",
            "record_id": "record",
            "linked_at_utc": "2024-01-01T01:00:00Z",
            "recorded_at_utc": "2024-01-01T01:00:00Z",
            "maturity_status": "matured",
            "revision_number": 1,
            "observations": [],
        }
    )
    assert completed_outcomes(tied)[0]["outcome_id"] == "outcome-z"

    bent = _archive()
    bent["records"][0]["experimental_forecasts"][0]["quantiles"] = {
        "0.9": [90.0],
        "0.1": [110.0],
    }
    assert chronology_violation(bent) == "quantile_not_monotonic"

    same_model = model_version_key("shared", "v1", "features", "cal-a", "p")
    other_model = model_version_key("shared", "v1", "features", "cal-b", "p")
    assert same_model != other_model
