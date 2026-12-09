"""Python-to-compiled parity for the representative trajectory ensemble."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "representative_trajectory_ensemble_v1.json"
RESEARCH = ROOT / "tests" / "fixtures" / FIXTURE
SWIFT = (
    ROOT.parent
    / "aegis-observational"
    / "Tests"
    / "Fixtures"
    / FIXTURE
)


def _bootstrap() -> None:
    package = ROOT / "ml_research"
    export = package / "mobile_export"

    def ensure(name: str, path: Path) -> None:
        if name in sys.modules:
            return
        module = types.ModuleType(name)
        module.__path__ = [str(path)]  # type: ignore[attr-defined]
        module.__package__ = name
        sys.modules[name] = module

    sys.path.insert(0, str(ROOT))
    ensure("ml_research", package)
    ensure("ml_research.mobile_export", export)


def test_representative_ensemble_is_byte_identical_and_exact() -> None:
    _bootstrap()
    from ml_research.mobile_export.representative_ensemble import (
        MEMBER_ORDER,
        measure_python_parity,
    )

    research = RESEARCH.read_bytes()
    swift = SWIFT.read_bytes()
    digest = hashlib.sha256(research).hexdigest()
    assert research == swift
    assert hashlib.sha256(swift).hexdigest() == digest
    manifest = json.loads(
        (RESEARCH.parent / "lightweight_fixtures_manifest_v1.json").read_text(
            encoding="utf-8"
        )
    )
    recorded = manifest["files"][FIXTURE]
    assert recorded["sha256"] == digest
    assert recorded["bytes"] == len(research)
    swift_manifest = json.loads(
        (SWIFT.parent / "lightweight_fixtures_manifest_v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert swift_manifest["files"][FIXTURE] == recorded

    document = json.loads(research.decode("utf-8"))
    architecture = document["architecture"]
    assert architecture["horizon_steps"] == 48
    assert architecture["independent_estimators"] == 40
    assert architecture["conditioned_estimators"] == 40
    assert architecture["residual_estimators"] == 25
    assert architecture["num_leaves"] == 31
    assert architecture["nodes_per_tree"] == 61
    assert architecture["max_depth"] == 5
    assert architecture["feature_width"] == 60
    assert architecture["full_horizon_forest_count"] == 3160
    assert architecture["training_learning_rate"] == 0.05
    assert document["weights"] == "synthetic"
    assert document["not_a_trained_checkpoint"] is True
    assert document["not_personal_health_data"] is True
    assert document["members"].keys() == set(MEMBER_ORDER)
    assert len(document["cases"]) == 48

    measured = measure_python_parity(document)
    assert measured["ensemble_max_abs"] == 0.0
    assert measured["iphone_compatibility_claimed"] is False
    for name in MEMBER_ORDER:
        bench = measured["members"][name]
        assert bench["parity_max_abs"] == 0.0
        assert bench["batch_rows"] == 48
        assert bench["cold_init_seconds"] > 0.0
        assert bench["warm_single_seconds"] > 0.0
        assert bench["warm_batch_seconds"] > 0.0
        assert bench["peak_bytes"] > 0
        assert bench["iphone_compatibility_claimed"] is False
