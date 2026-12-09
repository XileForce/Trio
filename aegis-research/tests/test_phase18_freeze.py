"""Phase 1.8 freeze contracts. Personalized weights are a separate test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml_research.foundation.restoration import prediction_parity
from ml_research.manifest import sha256_file
from ml_research.models import LightGBMForecaster
from ml_research.phase17.neural_data import (
    apply_channel_stats,
    observation_mask,
    pack_typed,
)
from ml_research.phase17.typed_channels import (
    ModelSpec,
    build_model,
    roles_for,
    value_flags,
)
from ml_research.phase18.artifacts import save_checkpoint
from ml_research.phase18.freeze import (
    EPOCH_ID,
    MANIFEST_NAME,
    FreezeContractError,
    chronos_followup_decision,
    inspect_prior_epoch,
    seal_epoch,
    tree_digest,
    verify_phase18_manifest,
)
from ml_research.phase18.future_eval import (
    _parse_freeze_utc,
    classify_archive,
    evaluate_frozen,
)
from ml_research.phase18.restoration import (
    _windows_for,
    execute_portfolio,
    synthetic_lag_features,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _tables(n_steps: int = 48) -> dict:
    start = 1_700_000_000
    events = [start + step * 300 for step in range(n_steps)]
    glucose = 110.0 + 6.0 * np.sin(np.arange(n_steps) / 5.0)
    return {
        "cgm": {
            "event_utc": events,
            "glucose_mgdl": [float(value) for value in glucose],
        }
    }


def _identity(horizon: int = 4) -> dict:
    return {
        "weight_class": "synthetic_engineering",
        "distinguished_from_personalized": True,
        "horizon": horizon,
        "executable_lightgbm": "independent_synthetic",
        "lightgbm_groups": {
            "independent_synthetic": {
                "relative_dir": "lightgbm/independent_synthetic",
                "role": "synthetic_engineering",
            }
        },
        "lstm": {
            "checkpoint": "lstm/model.pt",
            "sidecar": "lstm/model.sidecar.json",
            "context_length": 8,
            "contract": "synthetic",
        },
        "ensemble": {
            "components": ["lightgbm", "lstm"],
            "weights": [0.5, 0.5],
            "scheme": "equal",
            "refit": False,
        },
        "preprocessing": {
            "lightgbm": "synthetic_lag_matrix_v1",
            "lstm": "synthetic_window_v1",
            "refit": False,
        },
    }


def _manifest_body(identity: dict) -> dict:
    return {
        "freeze_version": "phase1.8_synthetic_v1",
        "freeze_created_utc": "2026-12-09T08:00:00Z",
        "code_commit": "synthetic",
        "dependency_versions": {"python": "test"},
        "weight_class": "synthetic_engineering",
        "external_hashes": {},
        "config_hashes": {"identity": "synthetic"},
        "identity": "portfolio_identity.json",
        "calibration": "calibration48.json",
        "eligibility": "eligibility.json",
        "feature_schema": "feature_schema.json",
        "normalization": "normalization.json",
        "ensemble": identity["ensemble"],
        "provenance": {"kind": "synthetic_engineering"},
        "last_inspected_boundary": {
            "protocol": "synthetic_engineering",
            "last_origin_utc": 1_700_003_000,
            "holdout_origin_sha256": "synthetic",
            "n_holdout_origins": 0,
        },
        "prospective": {
            "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c_pass": False,
            "n_post_freeze_cutoffs": 0,
        },
        "prior_epochs": {},
        "phone_export": "NOT_PERFORMED",
    }


def _train_synthetic(tmp: Path) -> tuple[dict, dict[str, bytes], np.ndarray]:
    horizon = 4
    context = 8
    tables = _tables()
    origins = np.asarray(
        tables["cgm"]["event_utc"][context:-horizon], dtype=np.int64
    )
    identity = _identity(horizon)
    names = ["glucose", "glucose_observed"]
    features = synthetic_lag_features(tables, origins, 3)
    events = np.asarray(tables["cgm"]["event_utc"], dtype=np.int64)
    values = np.asarray(tables["cgm"]["glucose_mgdl"], dtype=np.float64)
    lookup = {int(stamp): float(value) for stamp, value in zip(events, values)}
    targets = np.empty((len(origins), horizon), dtype=np.float64)
    for row, origin in enumerate(origins):
        for step in range(horizon):
            targets[row, step] = lookup[int(origin) + 300 * (step + 1)]
    blobs: dict[str, bytes] = {}
    for step in range(horizon):
        model = LightGBMForecaster(
            name=f"synthetic_h{step}",
            n_estimators=2,
            learning_rate=0.1,
            num_leaves=4,
            fit_quantiles=False,
        )
        model.fit(features, targets[:, step])
        text = model.m_pt.booster_.model_to_string().encode("utf-8")
        name = (
            "lightgbm/independent_synthetic/"
            f"independent_step_{step:02d}.txt"
        )
        blobs[name] = text
    windows = _windows_for(tables, origins, identity, names)
    roles = roles_for(tuple(names))
    spec = ModelSpec(
        family="lstm",
        encoder="typed",
        n_channels=len(names),
        context_length=context,
        horizon=horizon,
        hidden=8,
        n_layers=1,
        dropout=0.0,
        is_value=value_flags(roles),
        tier="synthetic_engineering",
    )
    stats = [
        {"center": 110.0, "scale": 10.0, "method": "zscore"},
        {"center": 0.0, "scale": 1.0, "method": "identity"},
    ]
    observed = observation_mask(windows, roles)
    scaled = apply_channel_stats(windows, observed, roles, stats)
    packed = pack_typed(scaled, observed)
    net = build_model(spec)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    target = torch.from_numpy(targets.astype(np.float32))
    inputs = torch.from_numpy(np.ascontiguousarray(packed))
    net.train()
    for _epoch in range(2):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((net(inputs)[:, :, 1] - target) ** 2)
        loss.backward()
        opt.step()
    net.eval()
    checkpoint = tmp / "model.pt"
    sidecar = {
        "names": names,
        "channel_stats": stats,
        "target_center": 110.0,
        "target_scale": 10.0,
        "spec": spec.as_dict(),
        "amp": "fp32",
    }
    save_checkpoint(checkpoint, net, sidecar)
    blobs["lstm/model.pt"] = checkpoint.read_bytes()
    sidecar_bytes = checkpoint.with_suffix(".sidecar.json").read_bytes()
    blobs["lstm/model.sidecar.json"] = sidecar_bytes
    schema = {"names": ["lag0", "lag1", "lag2"], "contract": "synthetic"}
    normalization = {
        "channel_stats": stats,
        "target_center": 110.0,
        "target_scale": 10.0,
        "refit": False,
    }
    calibration = {
        "offsets": [0.0] * horizon,
        "floor_pads": [20.0] * horizon,
        "holdout_used_for_fit": False,
    }
    eligibility = {
        "missing_insulin_is_not_zero": True,
        "live_alerts": False,
        "historical_holdout_is_prospective": False,
        "abstain_nonfinite_interval": True,
        "abstain_nonfinite_point": True,
        "short_horizon_steps": [],
        "max_width_mgdl": {},
    }
    blobs["portfolio_identity.json"] = json.dumps(identity, indent=2).encode()
    blobs["feature_schema.json"] = json.dumps(schema).encode()
    blobs["normalization.json"] = json.dumps(normalization).encode()
    blobs["calibration48.json"] = json.dumps(calibration).encode()
    blobs["eligibility.json"] = json.dumps(eligibility).encode()
    return identity, blobs, origins


def _seal_synthetic(tmp: Path) -> tuple[Path, np.ndarray, dict]:
    identity, blobs, origins = _train_synthetic(tmp)
    epoch = tmp / "epoch"
    seal_epoch(
        epoch,
        _manifest_body(identity),
        blobs,
        allow_public_synthetic=True,
    )
    tables = _tables()
    return epoch, origins, tables


def test_synthetic_restoration_matches_and_is_labeled(tmp_path: Path) -> None:
    epoch, origins, tables = _seal_synthetic(tmp_path)
    checked = verify_phase18_manifest(epoch)
    assert checked["passed"] is True
    assert checked["weight_class"] == "synthetic_engineering"
    first = execute_portfolio(epoch, tables, origins)
    second = execute_portfolio(epoch, tables, origins)
    assert first["weight_class"] == "synthetic_engineering"
    assert first["refit"] is False
    assert prediction_parity(first["point"], second["point"]) == 0.0
    assert prediction_parity(first["lightgbm"], second["lightgbm"]) == 0.0
    assert prediction_parity(first["lstm"], second["lstm"]) == 0.0
    assert int(np.sum(np.isfinite(first["point"]))) > 0


def test_manifest_rejects_a_missing_field(tmp_path: Path) -> None:
    epoch, _origins, _tables = _seal_synthetic(tmp_path)
    path = epoch / MANIFEST_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["code_commit"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    checked = verify_phase18_manifest(epoch)
    assert checked["passed"] is False
    assert any(
        item.startswith("missing:code_commit")
        for item in checked["mismatches"]
    )


def test_manifest_rejects_a_bad_hash_and_a_path_escape(tmp_path: Path) -> None:
    epoch, _origins, _tables = _seal_synthetic(tmp_path)
    path = epoch / MANIFEST_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["files"]["../outside.txt"] = "ab" * 32
    path.write_text(json.dumps(payload), encoding="utf-8")
    checked = verify_phase18_manifest(epoch)
    assert checked["passed"] is False
    assert "../outside.txt" in checked["mismatches"]


def test_manifest_rejects_incompatible_weights(tmp_path: Path) -> None:
    identity = _identity()
    identity["weight_class"] = "actual_personalized"
    identity["ensemble"]["weights"] = [0.2, 0.8]
    identity["horizon"] = 48
    body = _manifest_body(identity)
    body["weight_class"] = "actual_personalized"
    names = [f"column_{index}" for index in range(72)]
    blobs = {
        "portfolio_identity.json": json.dumps(identity).encode(),
        "feature_schema.json": json.dumps({"names": names}).encode(),
        "normalization.json": json.dumps({"refit": False}).encode(),
        "calibration48.json": json.dumps(
            {
                "offsets": [0.0] * 48,
                "floor_pads": [1.0] * 48,
                "holdout_used_for_fit": False,
            }
        ).encode(),
        "eligibility.json": json.dumps(
            {
                "missing_insulin_is_not_zero": True,
                "live_alerts": False,
                "historical_holdout_is_prospective": False,
            }
        ).encode(),
        "lstm/model.pt": b"not a checkpoint",
        "lstm/model.sidecar.json": json.dumps({"names": []}).encode(),
    }
    epoch = tmp_path / "bad_actual"
    seal_epoch(epoch, body, blobs, allow_public_synthetic=True)
    checked = verify_phase18_manifest(epoch)
    assert checked["passed"] is False
    assert "ensemble weights" in checked["mismatches"]


def test_prior_epoch_hash_ignores_matching_file_counts(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "a.txt").write_text("one", encoding="utf-8")
    (right / "a.txt").write_text("two", encoding="utf-8")
    assert tree_digest(left) != tree_digest(right)
    assert len(list(left.iterdir())) == len(list(right.iterdir()))
    manifest = {
        "files": {"a.txt": sha256_file(left / "a.txt")},
    }
    (left / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    intact = inspect_prior_epoch(left)
    assert intact["passed"] is True
    assert intact["pass_rule"] == "content_hash"
    (left / "a.txt").write_text("changed", encoding="utf-8")
    broken = inspect_prior_epoch(left)
    assert broken["passed"] is False
    assert broken["file_count"] == intact["file_count"]


def test_future_eval_pending_and_modes(tmp_path: Path) -> None:
    epoch, origins, tables = _seal_synthetic(tmp_path)
    pending = evaluate_frozen(epoch)
    assert pending["prospective_evidence"] == "PROSPECTIVE_VALIDATION_PENDING"
    assert pending["gate_1c_pass"] is False
    assert pending["n_post_freeze_cutoffs"] == 0
    assert pending["refit"] is False
    archive = tmp_path / "archive.json"
    archive.write_text(
        json.dumps(
            {
                "synthetic": True,
                "origins": [int(item) for item in origins],
                "tables": tables,
            }
        ),
        encoding="utf-8",
    )
    scored = evaluate_frozen(epoch, archive)
    assert scored["mode"] == "synthetic_engineering"
    assert scored["scored"] is True
    assert scored["gate_1c"] == "PROSPECTIVE_VALIDATION_PENDING"
    manifest = json.loads((epoch / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["weight_class"] = "actual_personalized"
    assert classify_archive(manifest, None)["prospective_evidence"] == (
        "PROSPECTIVE_VALIDATION_PENDING"
    )
    historical = classify_archive(
        manifest, {"origins": [1_700_000_000], "synthetic": False}
    )
    assert historical["mode"] == "historical_replay"
    replay = classify_archive(
        manifest, {"origins": [1_700_009_000], "synthetic": False}
    )
    assert replay["mode"] == "post_freeze_replay"
    freeze = _parse_freeze_utc(manifest["freeze_created_utc"])
    prospective = classify_archive(
        manifest,
        {
            "origins": [1_700_009_000],
            "synthetic": False,
            "forecasts": [
                {
                    "origin": 1_700_009_000,
                    "generated_utc": freeze + 10,
                    "outcome_utc": freeze + 400,
                }
            ],
        },
    )
    assert prospective["mode"] == "genuine_prospective"
    assert prospective["gate_1c_pass"] is False
    with pytest.raises(FreezeContractError):
        classify_archive(manifest, {"collect_from_phone": True})


def test_frozen_evaluation_does_not_rewrite_boosters(tmp_path: Path) -> None:
    epoch, origins, tables = _seal_synthetic(tmp_path)
    digest = sha256_file(
        epoch / "lightgbm/independent_synthetic/independent_step_00.txt"
    )
    execute_portfolio(epoch, tables, origins)
    assert (
        sha256_file(
            epoch / "lightgbm/independent_synthetic/independent_step_00.txt"
        )
        == digest
    )


def test_chronos_followup_is_deferred_without_training() -> None:
    decision = chronos_followup_decision()
    assert decision["status"] == "DEFERRED"
    assert decision["chronos3_finetune"] == "NOT_ATTEMPTED"
    assert decision["artifacts"] == "UNTOUCHED"


def test_contextual_lightgbm_schema_width_is_72(tmp_path: Path) -> None:
    from ml_research.config import Phase1Config
    from ml_research.ingest import ingest_export, load_processed_tables
    from ml_research.phase18.lightgbm_broad import masked_feature_contracts
    from ml_research.synthetic import generate_synthetic_export_xml

    xml_path = tmp_path / "export.xml"
    manual = tmp_path / "manual_context.csv"
    generate_synthetic_export_xml(
        xml_path, days=2, seed=4, manual_csv_path=manual
    )
    ingest_export(
        xml_path, tmp_path / "processed", Phase1Config(), manual_csv_path=manual
    )
    tables = load_processed_tables(tmp_path / "processed")
    origin = np.asarray([tables["cgm"]["event_utc"][400]], dtype=np.int64)
    features, names, _rates = masked_feature_contracts(
        tables, origin, Phase1Config()
    )
    assert len(names["contextual"]) == 72
    assert names["contextual"][0] == "bg_now"
    assert features["contextual"].shape[1] == 72


def test_actual_epoch_restore_when_published() -> None:
    root = Path(__file__).resolve().parents[1]
    epoch = root / "models_local" / EPOCH_ID
    if not (epoch / MANIFEST_NAME).is_file():
        pytest.skip("actual personalized epoch is local and unpublished")
    from ml_research.phase18.restoration import verify_actual_restoration

    result = verify_actual_restoration(root)
    assert result["weight_class"] == "actual_personalized"
    assert result["refit"] is False
    assert result["max_abs_mgdl"] == 0.0
