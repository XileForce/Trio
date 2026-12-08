"""Tier 4 scoring, ensembles, freeze hashes, and restoration."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from ml_research.phase16.sequence_challengers import (
    CompactPatchTSTForecaster,
    SequenceFitConfig,
    load_sequence_forecaster,
)
from ml_research.phase16.tier4_data import (
    align_holdout_quantiles,
    cohort_masks,
    phase15_finalist_join,
    slice_named_columns,
)
from ml_research.phase16.tier4_freeze import (
    evaluate_synthetic_future,
    probe_max_abs,
    restore_sequence_probe,
    verify_manifest_hashes,
    write_phase16_epoch,
)
from ml_research.phase16.tier4_metrics import (
    abstain_mask,
    dev_selection_calibration,
    distillation_gate,
    endpoint_table,
    fit_weight_bank,
    gate_1b,
    gate_1c,
    newey_west_mean_ci,
    promote_chronos2_120m,
    rare_event_table,
)


def _skill(lo: float) -> dict:
    return {"ci95_lo_pct": lo, "ci95_hi_pct": lo + 1.0, "n_common": 400}


def _scored(mae30: float, mae60: float) -> dict:
    return {
        "min_30": {"status": "SCORED", "mae": mae30, "n": 400},
        "min_60": {"status": "SCORED", "mae": mae60, "n": 400},
    }


def _skill_block(lo: float) -> dict:
    return {
        "min_30": {"block_bootstrap": {"72": _skill(lo)}},
        "min_60": {"block_bootstrap": {"72": _skill(lo)}},
    }


def test_120m_promotion_requires_the_matched_256_cut() -> None:
    refused = promote_chronos2_120m(21.0, 25.0, 26.0, n_matched=64)
    assert refused["promote"] is False
    promoted = promote_chronos2_120m(24.1, 24.7, 29.2, n_matched=256)
    assert promoted["promote"] is True
    behind = promote_chronos2_120m(25.0, 24.7, 29.2, n_matched=256)
    assert behind["promote"] is False


def test_ensemble_weights_sum_to_one_and_regularize() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(120.0, 10.0, 80)
    good = y + rng.normal(0.0, 1.0, 80)
    bad = y + rng.normal(0.0, 8.0, 80)
    bank = fit_weight_bank(y, {"good": good, "bad": bad}, regularize=1000.0)
    for name in ("mae", "mse", "regularized", "equal"):
        weights = np.asarray(bank[name]["weights"], dtype=np.float64)
        assert weights.shape == (2,)
        assert abs(float(np.sum(weights)) - 1.0) < 1e-5
        assert np.all(weights >= -1e-8)
    mse_gap = abs(bank["mse"]["weights"][0] - 0.5)
    reg_gap = abs(bank["regularized"]["weights"][0] - 0.5)
    assert reg_gap < mse_gap


def test_dev_masks_do_not_overlap() -> None:
    selection, calibration = dev_selection_calibration(40, embargo=4)
    assert not np.any(selection & calibration)
    assert int(np.sum(selection)) > 0
    assert int(np.sum(calibration)) > 0


def test_distillation_stays_closed_when_patchtst_matches() -> None:
    light = _scored(15.0, 24.0)
    patch = _scored(15.1, 24.1)
    teacher = _scored(14.8, 23.8)
    decision = distillation_gate(
        "chronos2_small_full",
        teacher,
        light,
        patch,
        _skill_block(1.0),
        _skill_block(1.0),
        license_id="Apache-2.0",
        license_allows_distillation=True,
    )
    assert decision["run"] is False


def test_distillation_opens_only_with_margin_and_license() -> None:
    light = _scored(16.0, 26.0)
    patch = _scored(15.5, 25.5)
    teacher = _scored(14.0, 23.5)
    opened = distillation_gate(
        "amazon/chronos-2",
        teacher,
        light,
        patch,
        _skill_block(2.0),
        _skill_block(2.0),
        license_id="Apache-2.0",
        license_allows_distillation=True,
    )
    refused = distillation_gate(
        "amazon/chronos-2",
        teacher,
        light,
        patch,
        _skill_block(2.0),
        _skill_block(2.0),
        license_id=None,
        license_allows_distillation=False,
    )
    assert opened["run"] is True
    assert refused["run"] is False


def test_gate_1b_keeps_lightgbm_without_a_positive_interval() -> None:
    kept = gate_1b(
        [
            {
                "name": "patchtst_compact",
                "family": "sequence",
                "mae30": 14.0,
                "mae60": 22.0,
                "n30": 400,
                "n60": 400,
                "skill30": _skill(-0.2),
                "skill60": _skill(0.4),
            }
        ],
        {30: 15.0, 60: 23.0},
    )
    assert kept["verdict"] == "RETAIN_LIGHTGBM_INCUMBENT"
    ensemble = gate_1b(
        [
            {
                "name": "diverse_mae",
                "family": "ensemble",
                "mae30": 14.0,
                "mae60": 21.0,
                "n30": 400,
                "n60": 400,
                "skill30": _skill(0.4),
                "skill60": _skill(0.5),
            }
        ],
        {30: 15.0, 60: 23.0},
    )
    assert ensemble["verdict"] == "HYBRID_ENSEMBLE_PROMISING"


def test_gate_1c_separates_freeze_readiness_from_prospective_evidence() -> None:
    ready = gate_1c(True, True, True, True, 0)
    assert ready["verdict"] == "PASS_FREEZE_READY"
    assert ready["prospective_evidence"] == "NO_POST_FREEZE_DATA_AVAILABLE"
    assert ready["historical_holdout_is_not_prospective"] is True
    blocked = gate_1c(True, False, True, True, 0)
    assert blocked["verdict"] == "BLOCKED"


def test_newey_west_interval_covers_a_zero_mean() -> None:
    values = np.random.default_rng(1).normal(0.0, 1.0, 500)
    report = newey_west_mean_ci(values, lags=(12,))
    row = report["12"]
    assert row["ci95_lo"] < 0.0 < row["ci95_hi"]


def test_rare_event_counts_a_known_hypoglycemic_path() -> None:
    labels = np.full((4, 48), 120.0)
    point = np.full((4, 48), 120.0)
    labels[0, :12] = 60.0
    point[0, :12] = 60.0
    point[1, :12] = 55.0
    labels[2, 0] = 100.0
    labels[2, 5] = 140.0
    point[2, 0] = 100.0
    point[2, 5] = 140.0
    table = rare_event_table(labels, point)
    hypo = table["hypoglycemia_60m"]
    assert hypo["tp"] == 1
    assert hypo["fp"] == 1
    assert hypo["recall"] == 1.0
    assert table["rapid_change_30m"]["tp"] == 1
    assert table["interval_minimum_60m"]["mae"] == pytest.approx(16.25)


def test_holdout_alignment_drops_development_rows() -> None:
    joined = np.array([10, 20, 30, 40], dtype=np.int64)
    quant = np.arange(40, dtype=np.float64).reshape(4, 5, 2)
    aligned = align_holdout_quantiles(
        np.array([10, 30, 99], dtype=np.int64),
        joined,
        quant,
        holdout_row_start=2,
    )
    assert np.isnan(aligned[0]).all()
    assert np.isnan(aligned[2]).all()
    assert aligned[1, 0, 0] == quant[2, 0, 0]


def test_phase15_join_keeps_holdout_disjoint() -> None:
    cutoffs = np.arange(0, 20 * 24 * 3600, 300, dtype=np.int64)
    joined = phase15_finalist_join(cutoffs)
    hold = set(int(i) for i in joined["holdout_index"])
    start = joined["holdout_row_start"]
    earlier = set(int(i) for i in joined["joined_index"][:start])
    assert hold.isdisjoint(earlier)
    assert joined["joined_index"].shape[0] == sum(joined["spans"].values())


def test_named_column_slice_preserves_order() -> None:
    matrix = np.arange(12, dtype=np.float64).reshape(3, 4)
    sliced = slice_named_columns(matrix, ["a", "b", "c", "d"], ["d", "a"])
    assert sliced.shape == (3, 2)
    assert np.array_equal(sliced[:, 0], matrix[:, 3])


def test_cohort_masks_partition_context() -> None:
    regime = np.array(["TRIO_ERA", "LOOP_ERA", "UNKNOWN_CONTROLLER_DEXCOM_G7"])
    wear = np.array([False, True, False])
    masks = cohort_masks(regime, wear)
    assert masks["trio_era"].tolist() == [True, False, False]
    assert masks["insulin_observed"].tolist() == [True, True, False]
    assert masks["cgm_only"].tolist() == [False, False, True]
    assert masks["contextual"].tolist() == [False, True, False]


def test_abstention_uses_the_prespecified_width() -> None:
    low = np.array([90.0, 90.0])
    high = np.array([120.0, 400.0])
    frac = np.array([1.0, 1.0])
    mask = abstain_mask(low, high, frac, 30)
    assert mask.tolist() == [False, True]


def test_freeze_manifest_detects_a_changed_byte(tmp_path: Path) -> None:
    epoch = tmp_path / "phase16_epoch"
    weight = epoch / "note.txt"
    epoch.mkdir()
    weight.write_text("frozen", encoding="utf-8")
    from ml_research.manifest import sha256_file

    digest = sha256_file(weight)
    write_phase16_epoch(
        epoch,
        {"files": {"note.txt": digest}, "external_hashes": {}},
        allow_public_synthetic=True,
    )
    assert verify_manifest_hashes(epoch)["passed"] is True
    weight.write_text("edited", encoding="utf-8")
    failed = verify_manifest_hashes(epoch)
    assert failed["passed"] is False
    assert failed["status"] == "BLOCKED"
    with pytest.raises(FileExistsError):
        write_phase16_epoch(
            epoch,
            {"files": {"note.txt": digest}},
            allow_public_synthetic=True,
        )


def test_sequence_checkpoint_roundtrip(tmp_path: Path) -> None:
    config = SequenceFitConfig(
        context_length=32,
        horizon=4,
        patch_size=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
        hidden=16,
    )
    model = CompactPatchTSTForecaster(config)
    model.net = model._new_net(2).to(model.device)
    model.mean = 100.0
    model.std = 10.0
    model.y_mean = 110.0
    model.y_std = 12.0
    path = tmp_path / "patch.pt"
    import torch

    torch.save(model.state_payload(), path)
    restored = load_sequence_forecaster(path)
    features = np.zeros((2, 32, 2), dtype=np.float32)
    features[:, :, 1] = 1.0
    original, lo, hi, _q = model.predict_quantiles(features)
    again, lo2, hi2, _q2 = restored.predict_quantiles(features)
    assert probe_max_abs(
        {"point": original, "lo": lo, "hi": hi},
        {"point": again, "lo": lo2, "hi": hi2},
    ) < 1e-5


def test_epoch_restoration_reloads_the_probe(tmp_path: Path) -> None:
    epoch = tmp_path / "phase16_epoch"
    epoch.mkdir()
    config = SequenceFitConfig(
        context_length=32,
        horizon=4,
        patch_size=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
    )
    model = CompactPatchTSTForecaster(config)
    model.net = model._new_net(2).to(model.device)
    model.y_mean = 0.0
    model.y_std = 1.0
    model.mean = 0.0
    model.std = 1.0
    import torch

    torch.save(model.state_payload(), epoch / "patchtst_tier3.pt")
    features = np.random.default_rng(2).normal(0.0, 1.0, (2, 32, 2))
    features = features.astype(np.float32)
    np.save(epoch / "probe_features.npy", features)
    point, low, high, _q = model.predict_quantiles(features)
    from ml_research.manifest import sha256_file

    write_phase16_epoch(
        epoch,
        {
            "files": {
                "patchtst_tier3.pt": sha256_file(epoch / "patchtst_tier3.pt"),
                "probe_features.npy": sha256_file(epoch / "probe_features.npy"),
            },
            "probe": {
                "model_file": "patchtst_tier3.pt",
                "point": point.reshape(-1).tolist(),
                "lo": low.reshape(-1).tolist(),
                "hi": high.reshape(-1).tolist(),
            },
        },
        allow_public_synthetic=True,
    )
    restored = restore_sequence_probe(epoch)
    assert restored["passed"] is True


def test_synthetic_future_does_not_accept_a_holdout() -> None:
    signature = inspect.signature(evaluate_synthetic_future)
    assert "holdout" not in signature.parameters
    report = evaluate_synthetic_future(10_000, n=16)
    assert report["n_before_embargo"] == 0
    assert report["holdout_was_read"] is False
    assert report["historical_holdout_is_not_prospective"] is True
    assert report["status"] == "READY_SYNTHETIC_FUTURE_ONLY"


def test_endpoint_table_reports_mae() -> None:
    labels = np.zeros((5, 48))
    point = np.ones((5, 48))
    table = endpoint_table(labels, point)
    assert table["min_30"]["mae"] == pytest.approx(1.0)
    assert table["min_60"]["n"] == 5
