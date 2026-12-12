#!/usr/bin/env python3
"""Efficiently prepare synthetic archive populations for segment benchmarks.

Writes archive v2 generation directories directly (rather than publishing
through the measured writer path, whose cost is the thing being measured).
All content is deterministic synthetic engineering data.
"""

import hashlib
import json
import sys
import uuid as uuid_mod
from pathlib import Path


def canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def write_generation(root: Path, record_id: str, index: int) -> str:
    name = str(
        uuid_mod.uuid5(
            uuid_mod.NAMESPACE_DNS, f"aegis-synthetic-bench-{record_id}"
        )
    )
    gen = root / name
    gen.mkdir(parents=True, exist_ok=False)
    base = index * 300
    horizons = list(range(5, 245, 5))
    point = 100.0 + (index % 7) * 0.5
    record = {
        "record_id": record_id,
        "evidence_classification": "synthetic_fixture",
        "bench_index": index,
        "origin_utc": base + 300,
        "input_cutoff_utc": base,
        "generated_utc": base + 300,
        "recorded_utc": base + 300,
        "model_identity": "synthetic_bench_v1",
        "freeze_receipt_sha256": hashlib.sha256(
            b"synthetic-bench-freeze"
        ).hexdigest(),
        "feature_contract_id": "synthetic_bench_contract",
        "calibration_identity": "synthetic_bench_calibration",
        "supported_horizons_min": horizons,
        "forecast_units": "mg/dL",
        "ml_forecasts": {f"{h}m": point for h in horizons},
        "forecast_availability": {f"{h}m": True for h in horizons},
        "uncertainty": {
            f"{h}m": {"low": point - 5.0, "point": point, "high": point + 5.0}
            for h in horizons
        },
        "native_trio_scenarios": {},
        "inference_perf_ms": 1.0,
    }
    line = canonical(record)
    record_digest = hashlib.sha256(line).hexdigest()
    payload = line + b"\n"
    manifest = {
        "schema_version": "aegis_shadow_archive_v2",
        "snapshot_id": name,
        "record_count": 1,
        "record_digests": {record_id: record_digest},
        "archive_sha256": hashlib.sha256(payload).hexdigest(),
        "healthkit_write_prohibited": True,
        "treatment_authority": False,
        "provenance_note": "self_generated_checksum_integrity_only",
    }
    (gen / "shadow_forecasts.jsonl").write_bytes(payload)
    (gen / "archive_manifest.json").write_bytes(canonical(manifest))
    return name


def main():
    root = Path(sys.argv[1])
    count = int(sys.argv[2])
    root.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        write_generation(root, f"bench-record-{i}", i)
    print(f"wrote {count} generations to {root}")


if __name__ == "__main__":
    main()
