"""Comparative forecast contract and complementarity metrics for Aegis vs Trio.

Evaluates Aegis alongside Trio's four native physiological scenarios
(IOB, COB, UAM, ZT) kept strictly separate. Never averages native scenarios
together, and treats ZT as a conditional physiological scenario rather than an
unconditional observed-outcome forecast.

If no authorized real native forecast archive exists, callers must report
``REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from ml_research.phase18.paired import time_block_ci

NATIVE_SCENARIOS: tuple[str, ...] = ("IOB", "COB", "UAM", "ZT")
ALLOWED_EVIDENCE_CLASSES: frozenset[str] = frozenset(
    {
        "synthetic_engineering",
        "previously_inspected_historical_replay",
        "post_freeze_replay",
        "genuine_prospective",
    }
)
NOT_MEASURED_STATUS = "REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED"
CONTRACT_VERSION = "phase111.trio_complementarity.v1"


@dataclass(frozen=True)
class ComparativeForecastRecord:
    origin_utc: int
    forecast_generated_utc: int
    forecast_available_utc: int
    native_software_id: str
    native_scenario: str
    native_available: tuple[bool, ...]
    aegis_model_id: str
    target_utc: tuple[int, ...]
    native_target_utc: tuple[int, ...]
    aegis_point: tuple[float, ...]
    aegis_q05: tuple[float, ...]
    aegis_q95: tuple[float, ...]
    native_point: tuple[float, ...]
    observed_outcome: tuple[float, ...]
    matured_mask: tuple[bool, ...]
    evidence_class: str
    aegis_abstain: tuple[bool, ...]
    synthetic: bool = True
    artifact_sha256: str = "synthetic-artifact"
    native_forecast_generated_utc: int | None = None
    native_forecast_available_utc: int | None = None
    outcome_available_utc: tuple[int | None, ...] | None = None


def validate_record_provenance(
    rec: ComparativeForecastRecord,
) -> tuple[bool, str | None]:
    """Verify timestamps, identities, intervals, and array alignment."""
    if rec.native_scenario not in NATIVE_SCENARIOS:
        return False, f"unknown_scenario:{rec.native_scenario}"
    if rec.evidence_class not in ALLOWED_EVIDENCE_CLASSES:
        return False, f"invalid_evidence_class:{rec.evidence_class}"
    if not rec.native_software_id or not rec.aegis_model_id:
        return False, "missing_model_or_software_id"
    if not rec.artifact_sha256:
        return False, "missing_artifact_identity"
    if rec.forecast_generated_utc < rec.origin_utc:
        return False, "generated_before_origin"
    if not rec.synthetic and rec.native_forecast_generated_utc is None:
        return False, "missing_native_forecast_generated_utc"
    if not rec.synthetic and rec.native_forecast_available_utc is None:
        return False, "missing_native_forecast_available_utc"
    if not rec.synthetic and rec.outcome_available_utc is None:
        return False, "missing_per_target_outcome_availability"
    if (
        rec.native_forecast_generated_utc is not None
        and rec.native_forecast_generated_utc < rec.origin_utc
    ):
        return False, "native_generated_before_origin"
    if (
        rec.native_forecast_available_utc is not None
        and rec.native_forecast_generated_utc is not None
        and rec.native_forecast_available_utc
        < rec.native_forecast_generated_utc
    ):
        return False, "native_available_before_generated"
    if rec.forecast_available_utc < rec.forecast_generated_utc:
        return False, "available_before_generated"
    n_aegis = len(rec.target_utc)
    if n_aegis == 0:
        return False, "empty_targets"
    if any(
        len(arr) != n_aegis
        for arr in (
            rec.aegis_point,
            rec.aegis_q05,
            rec.aegis_q95,
            rec.observed_outcome,
            rec.matured_mask,
            rec.aegis_abstain,
        )
    ):
        return False, "aegis_length_mismatch"
    if (
        rec.outcome_available_utc is not None
        and len(rec.outcome_available_utc) != n_aegis
    ):
        return False, "outcome_availability_length_mismatch"
    for idx, t_val in enumerate(rec.target_utc):
        if t_val <= rec.origin_utc:
            return False, "target_not_after_origin"
        if idx > 0 and t_val <= rec.target_utc[idx - 1]:
            return False, "targets_not_increasing"
        if not rec.aegis_abstain[idx]:
            if not (
                np.isfinite(rec.aegis_point[idx])
                and np.isfinite(rec.aegis_q05[idx])
                and np.isfinite(rec.aegis_q95[idx])
            ):
                if not rec.synthetic:
                    return False, "missing_or_malformed_uncertainty"
            elif not (
                rec.aegis_q05[idx] <= rec.aegis_point[idx] <= rec.aegis_q95[idx]
            ):
                return False, "inconsistent_interval_bounds"
        if rec.outcome_available_utc is not None:
            avail_i = rec.outcome_available_utc[idx]
            if avail_i is not None and avail_i < t_val:
                return False, "outcome_available_before_target"
    if rec.forecast_generated_utc >= rec.target_utc[-1]:
        return False, "forecast_generated_after_targets"
    if (
        rec.native_forecast_generated_utc is not None
        and rec.native_target_utc
        and rec.native_forecast_generated_utc >= rec.native_target_utc[-1]
    ):
        return False, "native_forecast_generated_after_targets"
    if len(rec.native_point) != len(rec.native_target_utc) or len(
        rec.native_available
    ) != len(rec.native_target_utc):
        return False, "native_length_mismatch"
    if rec.native_target_utc != rec.target_utc[: len(rec.native_target_utc)]:
        return False, "timestamp_disagreement"
    return True, None


def compute_archive_sha256(
    records: Sequence[ComparativeForecastRecord],
) -> str:
    """Deterministic SHA-256 over canonicalized ComparativeForecastRecord."""
    payload = [asdict(r) for r in records]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _expected_review_receipt_sha256(
    study_id: str,
    archive_sha256: str,
    reviewer_id: str,
    review_timestamp_utc: int,
) -> str:
    raw = (
        f"{study_id}:{archive_sha256}:{reviewer_id}:"
        f"{review_timestamp_utc}:independent_review"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _authorization_valid(
    auth: dict[str, Any] | None, records: Sequence[ComparativeForecastRecord]
) -> bool:
    if not isinstance(auth, dict):
        return False
    if not auth.get("study_id") or not auth.get("archive_sha256"):
        return False
    if auth.get("consent") != "granted_for_observational_research_only":
        return False
    if auth.get("independent_review_signoff") != "verified":
        return False
    reviewer_id = str(auth.get("reviewer_id") or "")
    review_ts = auth.get("review_timestamp_utc")
    receipt = str(auth.get("independent_review_receipt_sha256") or "")
    if (
        not reviewer_id
        or reviewer_id == str(auth["study_id"])
        or not isinstance(review_ts, int)
        or not receipt
    ):
        return False
    if not records or any(r.synthetic for r in records):
        return False
    arch_sha = compute_archive_sha256(records)
    if str(auth["archive_sha256"]) != arch_sha:
        return False
    expected = _expected_review_receipt_sha256(
        str(auth["study_id"]), arch_sha, reviewer_id, review_ts
    )
    if receipt != expected:
        return False
    return True


def evaluate_complementarity(
    records: Sequence[ComparativeForecastRecord],
    *,
    is_real_authorized_archive: bool = False,
    authorization_manifest: dict[str, Any] | None = None,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate each native scenario separately against matched Aegis."""
    if is_real_authorized_archive and not _authorization_valid(
        authorization_manifest, records
    ):
        return {
            "contract_version": CONTRACT_VERSION,
            "status": NOT_MEASURED_STATUS,
            "real_trio_complementarity": NOT_MEASURED_STATUS,
            "reason": "authorization_manifest_missing_or_synthetic_present",
            "scenarios": {},
        }
    if not is_real_authorized_archive and not any(r.synthetic for r in records):
        return {
            "contract_version": CONTRACT_VERSION,
            "status": NOT_MEASURED_STATUS,
            "real_trio_complementarity": NOT_MEASURED_STATUS,
            "scenarios": {},
        }

    excluded: list[dict[str, Any]] = []
    buckets: dict[tuple[str, int, str], list[ComparativeForecastRecord]] = {}
    for rec in records:
        if is_real_authorized_archive and rec.synthetic:
            excluded.append(
                {
                    "origin_utc": rec.origin_utc,
                    "scenario": rec.native_scenario,
                    "reason": "synthetic_in_real_archive",
                }
            )
            continue
        ok, reason = validate_record_provenance(rec)
        if not ok:
            excluded.append(
                {
                    "origin_utc": rec.origin_utc,
                    "scenario": rec.native_scenario,
                    "reason": reason,
                }
            )
            continue
        key = (rec.evidence_class, rec.origin_utc, rec.native_scenario)
        buckets.setdefault(key, []).append(rec)

    by_scenario: dict[str, list[ComparativeForecastRecord]] = {
        s: [] for s in NATIVE_SCENARIOS
    }
    evidence_classes_seen: set[str] = set()
    duplicates_dropped = 0
    conflicts_quarantined = 0
    for key, group in sorted(buckets.items()):
        if len(group) > 1:
            first = group[0]
            same = all(asdict(r) == asdict(first) for r in group[1:])
            if not same:
                conflicts_quarantined += 1
                excluded.append(
                    {
                        "origin_utc": first.origin_utc,
                        "scenario": first.native_scenario,
                        "reason": "conflicting_duplicate_outcome_or_forecast",
                    }
                )
                continue
            duplicates_dropped += len(group) - 1
        chosen = group[0]
        evidence_classes_seen.add(chosen.evidence_class)
        by_scenario[chosen.native_scenario].append(chosen)

    if len(evidence_classes_seen) > 1:
        return {
            "contract_version": CONTRACT_VERSION,
            "status": NOT_MEASURED_STATUS,
            "real_trio_complementarity": NOT_MEASURED_STATUS,
            "reason": "mixed_evidence_classes_refused",
            "evidence_classes": sorted(evidence_classes_seen),
            "n_conflicts_quarantined": conflicts_quarantined,
            "n_excluded_records": len(excluded),
            "excluded_reasons": excluded,
            "scenarios": {},
        }

    scenarios_out: dict[str, Any] = {}
    for scenario in NATIVE_SCENARIOS:
        rows = sorted(by_scenario[scenario], key=lambda item: item.origin_utc)
        if not rows:
            continue
        scenarios_out[scenario] = _score_scenario(
            scenario, rows, n_boot=n_boot, seed=seed
        )

    valid_count = sum(len(v) for v in by_scenario.values())
    total_matched_cells = sum(
        int(v.get("shared_cell_count", 0)) for v in scenarios_out.values()
    )
    if is_real_authorized_archive and (
        valid_count == 0 or total_matched_cells == 0
    ):
        return {
            "contract_version": CONTRACT_VERSION,
            "status": NOT_MEASURED_STATUS,
            "real_trio_complementarity": NOT_MEASURED_STATUS,
            "n_conflicts_quarantined": conflicts_quarantined,
            "n_excluded_records": len(excluded),
            "excluded_reasons": excluded,
            "scenarios": scenarios_out,
        }

    return {
        "contract_version": CONTRACT_VERSION,
        "status": (
            "SYNTHETIC_DEMONSTRATION"
            if not is_real_authorized_archive
            else "REAL_ARCHIVE_EVALUATED"
        ),
        "real_trio_complementarity": (
            "MEASURED" if is_real_authorized_archive else NOT_MEASURED_STATUS
        ),
        "scenarios_averaged": False,
        "evidence_classes": sorted(evidence_classes_seen),
        "n_valid_records": valid_count,
        "n_duplicates_dropped": duplicates_dropped,
        "n_conflicts_quarantined": conflicts_quarantined,
        "n_excluded_records": len(excluded),
        "excluded_reasons": excluded,
        "scenarios": scenarios_out,
    }


def _score_scenario(
    scenario: str,
    rows: Sequence[ComparativeForecastRecord],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    max_h = max(min(len(r.target_utc), len(r.native_target_utc)) for r in rows)
    n_rows = len(rows)
    y_true = np.full((n_rows, max_h), np.nan, dtype=np.float64)
    a_pred = np.full((n_rows, max_h), np.nan, dtype=np.float64)
    n_pred = np.full((n_rows, max_h), np.nan, dtype=np.float64)
    a_abs = np.full((n_rows, max_h), np.nan, dtype=np.float64)
    n_abs = np.full((n_rows, max_h), np.nan, dtype=np.float64)
    origins = np.array([r.origin_utc for r in rows], dtype=np.int64)

    aegis_missing_cells = 0
    native_missing_cells = 0
    total_horizon_cells = 0
    horizon_mismatch_records = 0

    for i, rec in enumerate(rows):
        if len(rec.native_point) != len(rec.aegis_point):
            horizon_mismatch_records += 1
        shared_h = min(len(rec.target_utc), len(rec.native_target_utc))
        for h in range(shared_h):
            total_horizon_cells += 1
            a_ok = (not rec.aegis_abstain[h]) and np.isfinite(
                rec.aegis_point[h]
            )
            n_ok = rec.native_available[h] and np.isfinite(rec.native_point[h])
            if not a_ok:
                aegis_missing_cells += 1
            if not n_ok:
                native_missing_cells += 1
            out_avail_ok = True
            if rec.outcome_available_utc is not None:
                avail_h = rec.outcome_available_utc[h]
                cutoff_h = max(
                    rec.forecast_generated_utc, rec.forecast_available_utc
                )
                if rec.native_forecast_generated_utc is not None:
                    cutoff_h = max(cutoff_h, rec.native_forecast_generated_utc)
                if rec.native_forecast_available_utc is not None:
                    cutoff_h = max(cutoff_h, rec.native_forecast_available_utc)
                out_avail_ok = (
                    avail_h is not None
                    and avail_h > cutoff_h
                    and rec.target_utc[h] > rec.forecast_generated_utc
                )
            if (
                a_ok
                and n_ok
                and out_avail_ok
                and rec.matured_mask[h]
                and np.isfinite(rec.observed_outcome[h])
            ):
                yt = float(rec.observed_outcome[h])
                ap = float(rec.aegis_point[h])
                np_v = float(rec.native_point[h])
                y_true[i, h] = yt
                a_pred[i, h] = ap
                n_pred[i, h] = np_v
                a_abs[i, h] = abs(ap - yt)
                n_abs[i, h] = abs(np_v - yt)

    matched = np.isfinite(a_abs) & np.isfinite(n_abs)
    shared_origins = int(np.sum(np.any(matched, axis=1)))
    shared_cells = int(np.sum(matched))
    if shared_cells == 0:
        return {
            "scenario": scenario,
            "scientific_interpretation": (
                "conditional_zero_temp_scenario_descriptive_only"
                if scenario == "ZT"
                else "physiological_scenario_matched_comparison"
            ),
            "shared_origin_count": 0,
            "shared_cell_count": 0,
            "horizon_mismatch_records": horizon_mismatch_records,
            "aegis_missing_rate": round(
                aegis_missing_cells / max(total_horizon_cells, 1), 4
            ),
            "native_missing_rate": round(
                native_missing_cells / max(total_horizon_cells, 1), 4
            ),
            "insufficient_matched_data": True,
        }

    a_err = a_pred[matched] - y_true[matched]
    n_err = n_pred[matched] - y_true[matched]
    a_mae = float(np.mean(np.abs(a_err)))
    n_mae = float(np.mean(np.abs(n_err)))
    a_rmse = float(np.sqrt(np.mean(a_err**2)))
    n_rmse = float(np.sqrt(np.mean(n_err**2)))
    disagreement = np.abs(a_pred[matched] - n_pred[matched])

    if shared_cells >= 2 and np.std(a_err) > 1e-9 and np.std(n_err) > 1e-9:
        err_corr = float(np.corrcoef(a_err, n_err)[0, 1])
    else:
        err_corr = None

    # Exploratory outcome-defined large native error subgroup (top 10%)
    n_abs_flat = np.abs(n_err)
    a_abs_flat = np.abs(a_err)
    thresh_n = float(np.percentile(n_abs_flat, 90))
    thresh_a = float(np.percentile(a_abs_flat, 90))
    large_n = n_abs_flat >= thresh_n
    large_a = a_abs_flat >= thresh_a
    tail_overlap = float(
        np.sum(large_n & large_a) / max(int(np.sum(large_n)), 1)
    )
    a_mae_large_native = float(np.mean(a_abs_flat[large_n]))
    n_mae_large_native = float(np.mean(n_abs_flat[large_n]))

    # Turning-point error (where observed trajectory changes sign of delta)
    tp_a: list[float] = []
    tp_n: list[float] = []
    for i in range(n_rows):
        for h in range(1, max_h - 1):
            if matched[i, h - 1] and matched[i, h] and matched[i, h + 1]:
                d1 = y_true[i, h] - y_true[i, h - 1]
                d2 = y_true[i, h + 1] - y_true[i, h]
                if d1 * d2 < 0:
                    tp_a.append(float(a_abs[i, h]))
                    tp_n.append(float(n_abs[i, h]))

    # Elapsed-time block bootstrap on per-origin paired MAE diff
    row_diff = np.full(n_rows, np.nan, dtype=np.float64)
    for i in range(n_rows):
        if np.any(matched[i]):
            row_diff[i] = float(
                np.mean(a_abs[i, matched[i]] - n_abs[i, matched[i]])
            )
    ok_rows = np.isfinite(row_diff)
    ci_info = time_block_ci(
        row_diff[ok_rows],
        origins[ok_rows],
        6 * 3600,
        n_boot=n_boot,
        seed=seed,
    )

    per_horizon = []
    for h in range(max_h):
        m_h = matched[:, h]
        if np.any(m_h):
            per_horizon.append(
                {
                    "step": h + 1,
                    "n": int(np.sum(m_h)),
                    "aegis_mae": round(float(np.mean(a_abs[m_h, h])), 4),
                    "native_mae": round(float(np.mean(n_abs[m_h, h])), 4),
                }
            )

    return {
        "scenario": scenario,
        "scientific_interpretation": (
            "conditional_zero_temp_scenario_descriptive_only"
            if scenario == "ZT"
            else "physiological_scenario_matched_comparison"
        ),
        "shared_origin_count": shared_origins,
        "shared_cell_count": shared_cells,
        "horizon_mismatch_records": horizon_mismatch_records,
        "aegis_mae": round(a_mae, 4),
        "native_mae": round(n_mae, 4),
        "aegis_rmse": round(a_rmse, 4),
        "native_rmse": round(n_rmse, 4),
        "aegis_bias": round(float(np.mean(a_err)), 4),
        "native_bias": round(float(np.mean(n_err)), 4),
        "paired_mae_diff_aegis_minus_native": round(a_mae - n_mae, 4),
        "paired_mae_diff_block_ci95": ci_info,
        "error_correlation": round(err_corr, 4)
        if err_corr is not None
        else None,
        "disagreement_mean": round(float(np.mean(disagreement)), 4),
        "disagreement_p95": round(float(np.percentile(disagreement, 95)), 4),
        "tail_error_overlap": round(tail_overlap, 4),
        "outcome_defined_exploratory_large_native_error": {
            "outcome_defined_exploratory": True,
            "n_cells": int(np.sum(large_n)),
            "aegis_mae": round(a_mae_large_native, 4),
            "native_mae": round(n_mae_large_native, 4),
        },
        "turning_point_n": len(tp_a),
        "turning_point_aegis_mae": round(float(np.mean(tp_a)), 4)
        if tp_a
        else None,
        "turning_point_native_mae": round(float(np.mean(tp_n)), 4)
        if tp_n
        else None,
        "aegis_missing_rate": round(
            aegis_missing_cells / max(total_horizon_cells, 1), 4
        ),
        "native_missing_rate": round(
            native_missing_cells / max(total_horizon_cells, 1), 4
        ),
        "per_horizon": per_horizon,
        "insufficient_matched_data": False,
    }


def build_synthetic_complementarity_suite() -> dict[str, Any]:
    """Deterministic synthetic demonstrations covering all 8 Wave 4 cases."""
    t0 = 1_720_000_000

    def _mk(
        offset: int,
        scenario: str,
        aegis_pt: Sequence[float],
        native_pt: Sequence[float],
        obs: Sequence[float],
        *,
        abstain: Sequence[bool] = (False, False, False, False),
        native_avail: Sequence[bool] = (True, True, True, True),
        nat_targets: Sequence[int] | None = None,
        gen_offset: int = 0,
    ) -> ComparativeForecastRecord:
        orig = t0 + offset * 3600
        t_aegis = tuple(orig + (h + 1) * 300 for h in range(len(aegis_pt)))
        t_nat = (
            tuple(nat_targets)
            if nat_targets is not None
            else tuple(orig + (h + 1) * 300 for h in range(len(native_pt)))
        )
        return ComparativeForecastRecord(
            origin_utc=orig,
            forecast_generated_utc=orig + gen_offset,
            forecast_available_utc=orig + max(gen_offset, 0),
            native_software_id="trio_synthetic_v1",
            native_scenario=scenario,
            native_available=tuple(native_avail),
            aegis_model_id="aegis_synthetic_v1",
            target_utc=t_aegis,
            native_target_utc=t_nat,
            aegis_point=tuple(aegis_pt),
            aegis_q05=tuple(x - 10.0 for x in aegis_pt),
            aegis_q95=tuple(x + 10.0 for x in aegis_pt),
            native_point=tuple(native_pt),
            observed_outcome=tuple(obs),
            matured_mask=(True,) * len(obs),
            evidence_class="synthetic_engineering",
            aegis_abstain=tuple(abstain),
            synthetic=True,
        )

    # Case 1 (IOB): Aegis adds independent predictive info (lower MAE, low corr)
    case_1 = [
        _mk(
            0,
            "IOB",
            [101, 105, 102, 108],
            [115, 120, 125, 130],
            [100, 106, 101, 109],
        ),
        _mk(
            6,
            "IOB",
            [112, 118, 115, 121],
            [128, 130, 135, 140],
            [110, 119, 114, 120],
        ),
        _mk(
            12,
            "IOB",
            [122, 126, 120, 118],
            [105, 108, 110, 112],
            [120, 125, 121, 119],
        ),
    ]
    # Case 2 (COB): Aegis makes the same mistakes as native (correlated errors)
    case_2 = [
        _mk(
            20,
            "COB",
            [130, 135, 140, 145],
            [131, 136, 141, 146],
            [110, 112, 115, 118],
        ),
        _mk(
            26, "COB", [95, 90, 88, 85], [96, 91, 89, 86], [115, 112, 110, 108]
        ),
    ]
    # Case 3 (UAM): Native more accurate
    case_3 = [
        _mk(
            40,
            "UAM",
            [130, 135, 140, 145],
            [111, 113, 116, 119],
            [110, 112, 115, 118],
        ),
    ]
    # Cases 4-8 (ZT & edge cases): abstain, unavail, horizon, ts, prov
    case_4_abstain = _mk(
        50,
        "ZT",
        [110, 112, 114, 116],
        [100, 102, 104, 106],
        [105, 107, 109, 111],
        abstain=(True, True, False, False),
    )
    case_5_nat_unavail = _mk(
        56,
        "ZT",
        [110, 112, 114, 116],
        [100, 102, 104, 106],
        [105, 107, 109, 111],
        native_avail=(False, False, True, True),
    )
    case_6_horizon_diff = _mk(
        62,
        "IOB",
        [101, 102, 103, 104],
        [105, 106],
        [100, 101, 102, 103],
        native_avail=(True, True),
    )
    case_7_ts_disagree = _mk(
        70,
        "IOB",
        [101, 102, 103, 104],
        [105, 106, 107, 108],
        [100, 101, 102, 103],
        nat_targets=[t0 + 70 * 3600 + 999] * 4,
    )
    case_8_bad_prov = _mk(
        76,
        "IOB",
        [101, 102, 103, 104],
        [105, 106, 107, 108],
        [100, 101, 102, 103],
        gen_offset=-60,
    )

    suite = (
        case_1
        + case_2
        + case_3
        + [
            case_4_abstain,
            case_5_nat_unavail,
            case_6_horizon_diff,
            case_7_ts_disagree,
            case_8_bad_prov,
        ]
    )
    return evaluate_complementarity(
        suite, is_real_authorized_archive=False, n_boot=50
    )
