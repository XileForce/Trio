"""Deterministic synthetic Apple Health export.xml generator."""

from __future__ import annotations

import csv
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _fmt_hk(epoch_sec: int, offset_hours: int) -> str:
    """Format epoch seconds as Apple Health timestamp with fixed offset."""
    tz = timezone(timedelta(hours=offset_hours))
    dt = datetime.fromtimestamp(epoch_sec, tz=tz)
    return dt.strftime("%Y-%m-%d %H:%M:%S %z")


def generate_synthetic_export_xml(
    xml_path: str | Path,
    days: int = 21,
    seed: int = 42,
    manual_csv_path: str | Path | None = None,
) -> Path:
    """Generate a realistic synthetic Apple Health export.xml for Phase 1."""
    out_path = Path(xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    base_dt = datetime(
        2026, 11, 1, 0, 0, 0, tzinfo=timezone(timedelta(hours=-8))
    )
    start_epoch = int(base_dt.timestamp())
    total_steps = days * 288

    # Sensor gap: 3h gap on day 5
    gap_start_step = 5 * 288 + 100
    gap_end_step = gap_start_step + 36
    # Missing insulin window: 8h gap on day 8
    ins_gap_start = 8 * 288 + 60
    ins_gap_end = ins_gap_start + 96
    # Timezone shift after day 11 (-0800 -> -0500)
    tz_shift_step = 11 * 288

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<HealthData locale="en_US">',
        (
            '  <ExportDate value="'
            f'{_fmt_hk(start_epoch + total_steps * 300, -8)}"/>'
        ),
    ]

    manual_rows: list[list[str]] = []
    bg = 115.0
    meal_impulse = 0.0
    exercise_impulse = 0.0
    iob_state = 0.0

    for step in range(total_steps):
        t = start_epoch + step * 300
        offset_h = -5 if step >= tz_shift_step else -8
        hour = ((step % 288) * 5) / 60.0

        # Scheduled meals at ~08:00, ~13:00, ~19:00
        carbs = 0.0
        if step % 288 in {96, 156, 228}:
            carbs = rng.choice([30.0, 45.0, 60.0])
            meal_impulse += carbs * 0.45
            retro_lag = 1500 if (step % 576 == 96) else 15
            lines.append(
                "  <Record type="
                '"HKQuantityTypeIdentifierDietaryCarbohydrates" '
                f'sourceName="Trio" unit="g" '
                f'creationDate="{_fmt_hk(t + retro_lag, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t, offset_h)}" value="{carbs:.1f}"/>'
            )
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierDietaryFatTotal" '
                f'sourceName="Trio" unit="g" '
                f'creationDate="{_fmt_hk(t + retro_lag, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t, offset_h)}" value="{carbs * 0.3:.1f}"/>'
            )
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierDietaryProtein" '
                f'sourceName="Trio" unit="g" '
                f'creationDate="{_fmt_hk(t + retro_lag, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t, offset_h)}" value="{carbs * 0.4:.1f}"/>'
            )
            if manual_csv_path is not None and step % 576 == 228:
                manual_rows.append(
                    [str(t), str(t + 60), "high_fat_meal", "1.0"]
                )

        # Daily workout on even days at ~17:00 (30 min)
        if step % 576 == 204:
            w_end = t + 1800
            lines.append(
                "  <Workout workoutActivityType="
                '"HKWorkoutActivityTypeRunning" '
                f'duration="30.0" durationUnit="min" '
                f'sourceName="Synthetic\u2019s Apple Watch" '
                f'creationDate="{_fmt_hk(w_end + 120, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(w_end, offset_h)}">'
                f"<WorkoutStatistics "
                f'type="HKQuantityTypeIdentifierActiveEnergyBurned" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(w_end, offset_h)}" '
                f'sum="280.0" unit="kcal"/></Workout>'
            )
            exercise_impulse -= 8.0

        # Induced hypo episodes every ~2.5 days for episode-clustering tests
        if step % 720 == 40:
            iob_state += 1.6

        # Insulin delivery (skip during missing insulin window)
        if not (ins_gap_start <= step < ins_gap_end):
            basal_u = 0.08 if bg > 95 else 0.02
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierInsulinDelivery" '
                f'sourceName="Trio" unit="IU" '
                f'creationDate="{_fmt_hk(t + 305, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t + 300, offset_h)}" '
                f'value="{basal_u:.3f}">'
                f'<MetadataEntry key="HKInsulinDeliveryReason" value="1"/>'
                f'<MetadataEntry key="Trio Insulin Type" value="Lyumjev"/>'
                f'<MetadataEntry key="com.loopkit.InsulinKit.'
                f'MetadataKeyScheduledBasalRate" value="0.80"/>'
                f"</Record>"
            )
            if carbs > 0 or bg > 175.0:
                bolus_u = round(carbs / 12.0 + max(0.0, (bg - 120.0) / 55.0), 2)
                if bolus_u > 0.05:
                    iob_state += bolus_u * 0.25
                    lines.append(
                        "  <Record type="
                        '"HKQuantityTypeIdentifierInsulinDelivery" '
                        f'sourceName="Trio" unit="IU" '
                        f'creationDate="{_fmt_hk(t + 15, offset_h)}" '
                        f'startDate="{_fmt_hk(t, offset_h)}" '
                        f'endDate="{_fmt_hk(t, offset_h)}" '
                        f'value="{bolus_u:.2f}">'
                        '<MetadataEntry key="HKInsulinDeliveryReason" '
                        'value="2"/>'
                        '<MetadataEntry key="Trio Insulin Type" '
                        'value="Lyumjev"/>'
                        f"</Record>"
                    )

        # Update physiological BG state
        circadian = 0.3 * math.sin(2.0 * math.pi * hour / 24.0)
        bg = (
            bg
            + meal_impulse * 0.22
            + exercise_impulse * 0.25
            - iob_state * 3.8
            + circadian
            + (115.0 - bg) * 0.03
            + rng.gauss(0.0, 2.2)
        )
        bg = max(42.0, min(320.0, bg))
        meal_impulse *= 0.80
        exercise_impulse *= 0.85
        iob_state *= 0.88

        # Emit CGM readings (skip sensor gap)
        if not (gap_start_step <= step < gap_end_step):
            bg_val = round(bg, 1)
            # Dexcom G7 (+3h HealthKit write delay)
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierBloodGlucose" '
                f'sourceName="Dexcom G7" unit="mg/dL" '
                f'creationDate="{_fmt_hk(t + 10805, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t, offset_h)}" value="{bg_val:.1f}"/>'
            )
            # Trio duplicate (+24h HealthKit write delay)
            if step % 2 == 0:
                lines.append(
                    f'  <Record type="HKQuantityTypeIdentifierBloodGlucose" '
                    f'sourceName="Trio" unit="mg/dL" '
                    f'creationDate="{_fmt_hk(t + 86100, offset_h)}" '
                    f'startDate="{_fmt_hk(t, offset_h)}" '
                    f'endDate="{_fmt_hk(t, offset_h)}" value="{bg_val:.1f}"/>'
                )

        # Wearable HR & ActiveEnergy every 10 min
        if step % 2 == 0:
            hr = 68.0 + (35.0 if (step % 576 in range(204, 210)) else 0.0)
            hr += rng.gauss(0.0, 3.0)
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierHeartRate" '
                f'sourceName="Synthetic\u2019s Apple Watch" unit="count/min" '
                f'creationDate="{_fmt_hk(t + 120, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t, offset_h)}" value="{hr:.1f}"/>'
            )
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierActiveEnergyBurned" '
                f'sourceName="Synthetic\u2019s Apple Watch" unit="Cal" '
                f'creationDate="{_fmt_hk(t + 180, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(t + 300, offset_h)}" value="4.2"/>'
            )

        # Daily SleepAnalysis & RestingHeartRate (delayed creationDate)
        if step % 288 == 264:
            sleep_end = t + 7 * 3600
            lines.append(
                f'  <Record type="HKCategoryTypeIdentifierSleepAnalysis" '
                f'sourceName="Synthetic\u2019s Apple Watch" '
                f'creationDate="{_fmt_hk(sleep_end + 18000, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(sleep_end, offset_h)}" '
                f'value="HKCategoryValueSleepAnalysisAsleepCore"/>'
            )
            lines.append(
                f'  <Record type="HKQuantityTypeIdentifierRestingHeartRate" '
                f'sourceName="Synthetic\u2019s Apple Watch" unit="count/min" '
                f'creationDate="{_fmt_hk(sleep_end + 72000, offset_h)}" '
                f'startDate="{_fmt_hk(t, offset_h)}" '
                f'endDate="{_fmt_hk(sleep_end, offset_h)}" value="56.0"/>'
            )

    lines.append("</HealthData>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if manual_csv_path is not None:
        mpath = Path(manual_csv_path)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with mpath.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["event_utc", "logged_utc", "tag", "value"])
            writer.writerows(manual_rows)

    return out_path
