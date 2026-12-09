"""Wave 1 tests: streaming incremental ingestion, reconciliation, and parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from ml_research.audit_health_export import BLOOD_GLUCOSE_TYPE, INSULIN_TYPE
from ml_research.ingest import MEAL_TYPE_MAP, ingest_export
from ml_research.phase112.incremental_ingest import incremental_ingest_export

_ROOT_TAG = "Health" + "Data"
_CARB_TYPE = next(
    k for k, v in MEAL_TYPE_MAP.items() if v == "carbs_g"
)


def _fmt_ts(offset_min: int, tz_hours: int = -8) -> str:
    tz = timezone(timedelta(hours=tz_hours))
    dt = datetime(2025, 1, 1, 10, 0, tzinfo=tz) + timedelta(
        minutes=offset_min
    )
    return dt.strftime("%Y-%m-%d %H:%M:%S %z")


def _write_xml(path: Path, records: list[str]) -> Path:
    body = "\n".join(records)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<{_ROOT_TAG}>\n{body}\n</{_ROOT_TAG}>\n",
        encoding="utf-8",
    )
    return path


def _bg(offset_min: int, val: float, tz_hours: int = -8) -> str:
    ts = _fmt_ts(offset_min, tz_hours)
    return (
        f'<Record type="{BLOOD_GLUCOSE_TYPE}" '
        'sourceName="Trio" unit="mg/dL" '
        f'creationDate="{ts}" startDate="{ts}" '
        f'endDate="{ts}" value="{val}"/>'
    )


def _ins(
    start_min: int, end_min: int, val: float, reason: str = "2"
) -> str:
    ts = _fmt_ts(start_min)
    end_ts = _fmt_ts(end_min)
    return (
        f'<Record type="{INSULIN_TYPE}" '
        'sourceName="Trio" unit="IU" '
        f'creationDate="{ts}" startDate="{ts}" '
        f'endDate="{end_ts}" value="{val}">'
        '<MetadataEntry key="HKMetadataKeyInsulinDeliveryReason" '
        f'value="{reason}"/></Record>'
    )


def _carb(offset_min: int, val: float) -> str:
    ts = _fmt_ts(offset_min)
    return (
        f'<Record type="{_CARB_TYPE}" '
        'sourceName="Trio" unit="g" '
        f'creationDate="{ts}" startDate="{ts}" '
        f'endDate="{ts}" value="{val}"/>'
    )


def test_incremental_ingest_parity_and_reconciliation(tmp_path: Path) -> None:
    xml_v1 = _write_xml(
        tmp_path / "export_v1.xml",
        [
            _bg(0, 110.0),
            _bg(5, 115.0),
            _bg(10, 120.0),
            _ins(0, 5, 0.1),
        ],
    )
    proc_v1 = tmp_path / "processed_v1"
    r1 = incremental_ingest_export(xml_v1, proc_v1, snapshot_id="v1")
    assert r1["reconciliation"]["cgm"]["new_rows"] == 3

    # Identical re-export reuses snapshot
    r1_same = incremental_ingest_export(
        xml_v1,
        proc_v1,
        previous_processed_dir=proc_v1,
        previous_xml_path=xml_v1,
    )
    assert r1_same["reused_identical_snapshot"] is True

    # v2: out-of-order, dup, historical correction, late ins/carb, tz shift
    xml_v2 = _write_xml(
        tmp_path / "export_v2.xml",
        [
            _bg(200, 130.0, tz_hours=-5),
            _bg(0, 110.0),
            _bg(0, 110.0),
            _bg(5, 118.0),
            _ins(0, 5, 0.1),
            _ins(10, 10, 1.2, reason="1"),
            _carb(5, 25.0),
        ],
    )
    proc_v2 = tmp_path / "processed_v2"
    r2 = incremental_ingest_export(
        xml_v2,
        proc_v2,
        previous_processed_dir=proc_v1,
        previous_xml_path=xml_v1,
        snapshot_id="v2",
    )
    cgm_rec = r2["reconciliation"]["cgm"]
    assert cgm_rec["unchanged_rows"] == 1
    assert cgm_rec["modified_rows"] == 1
    assert cgm_rec["new_rows"] == 1
    assert cgm_rec["missing_from_new_export"] == 1
    assert r2["reconciliation"]["insulin"]["new_rows"] == 1
    assert r2["reconciliation"]["meals"]["new_rows"] == 1
    assert r2["invalidation"]["input_feature_invalidation"]["cgm_history"]
    assert r2["invalidation"]["outcome_label_invalidation"] is not None

    # Exact parity against clean ingest_export
    clean_v2 = tmp_path / "clean_v2"
    ingest_export(xml_v2, clean_v2)
    for tbl in ("cgm", "cgm_raw", "insulin", "meals", "wearables", "workouts"):
        df_inc = pl.read_parquet(proc_v2 / f"{tbl}.parquet")
        df_cln = pl.read_parquet(clean_v2 / f"{tbl}.parquet")
        assert df_inc.equals(df_cln), f"Mismatch in {tbl}"


def test_interrupted_ingest_preserves_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_v1 = _write_xml(tmp_path / "export_v1.xml", [_bg(0, 110.0)])
    out_dir = tmp_path / "processed"
    incremental_ingest_export(xml_v1, out_dir, snapshot_id="v1")
    before = (out_dir / "ingestion_manifest.json").read_text(encoding="utf-8")

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(
        "ml_research.phase112.incremental_ingest.ingest_export", _boom
    )
    xml_v2 = _write_xml(tmp_path / "export_v2.xml", [_bg(5, 120.0)])
    with pytest.raises(RuntimeError, match="simulated crash"):
        incremental_ingest_export(xml_v2, out_dir, snapshot_id="v2")
    assert (out_dir / "ingestion_manifest.json").read_text(
        encoding="utf-8"
    ) == before
    assert not list(tmp_path.glob("*.staging.*"))
