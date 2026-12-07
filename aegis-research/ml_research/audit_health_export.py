"""Memory-bounded streaming audit of Apple Health export.xml (Phase 0).

Strictly uses lxml.etree.iterparse with immediate element and sibling
cleanup so multi-gigabyte Apple Health exports run in constant memory.
Outputs only anonymized, aggregated statistics with zero raw PHI.
"""

from __future__ import annotations

import argparse
import bisect
import math
import random
import re
import time
import zipfile
from array import array
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import lxml.etree as etree
import psutil

BLOOD_GLUCOSE_TYPE = "HKQuantityTypeIdentifierBloodGlucose"
INSULIN_TYPE = "HKQuantityTypeIdentifierInsulinDelivery"
INSULIN_REASON_KEYS = (
    "HKMetadataKeyInsulinDeliveryReason",
    "HKInsulinDeliveryReason",
)

NUTRITION_TYPES = (
    "HKQuantityTypeIdentifierDietaryCarbohydrates",
    "HKQuantityTypeIdentifierDietaryFatTotal",
    "HKQuantityTypeIdentifierDietaryProtein",
    "HKQuantityTypeIdentifierDietaryEnergyConsumed",
    "HKQuantityTypeIdentifierDietaryFiber",
    "HKQuantityTypeIdentifierDietarySugar",
)

WEARABLE_TYPES = (
    "HKQuantityTypeIdentifierHeartRate",
    "HKQuantityTypeIdentifierRestingHeartRate",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
    "HKQuantityTypeIdentifierActiveEnergyBurned",
    "HKQuantityTypeIdentifierBasalEnergyBurned",
    "HKQuantityTypeIdentifierStepCount",
    "HKQuantityTypeIdentifierAppleExerciseTime",
    "HKCategoryTypeIdentifierSleepAnalysis",
)

AUDITED_RECORD_TYPES = frozenset(
    {BLOOD_GLUCOSE_TYPE, INSULIN_TYPE, *NUTRITION_TYPES, *WEARABLE_TYPES}
)

_OWNER_DEVICE_RE = re.compile(
    r"^.+?'s\s+(iPhone|Apple\s*Watch|iPad|Mac|Watch)\b(.*)$",
    re.IGNORECASE,
)

_RESERVOIR_SIZE = 50_000


def anonymize_source_name(raw_name: str | None) -> str:
    """Scrub personal owner names from Apple device sourceName strings."""
    if not raw_name:
        return "Unknown"
    normalized = raw_name.replace("\u2018", "'").replace("\u2019", "'").strip()
    match = _OWNER_DEVICE_RE.match(normalized)
    if match:
        device = re.sub(r"\s+", " ", match.group(1)).strip()
        suffix = match.group(2)
        return f"<Owner>'s {device}{suffix}"
    return normalized


def parse_hk_timestamp(ts_str: str | None) -> tuple[int, int, int] | None:
    """Parse Apple Health timestamp into (epoch_sec, offset_min, day_ord)."""
    if not ts_str:
        return None
    try:
        if len(ts_str) == 25 and ts_str[19] == " ":
            iso = f"{ts_str[:19]}{ts_str[20:23]}:{ts_str[23:25]}"
            dt = datetime.fromisoformat(iso)
        else:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        return None

    epoch_sec = int(dt.timestamp())
    offset = dt.utcoffset()
    offset_min = int(offset.total_seconds() // 60) if offset is not None else 0
    local_day_ord = dt.date().toordinal()
    return epoch_sec, offset_min, local_day_ord


def _ordinal_to_iso(day_ord: int | None) -> str:
    """Convert date ordinal to YYYY-MM-DD."""
    if day_ord is None:
        return "N/A"
    return date.fromordinal(day_ord).isoformat()


def _quantiles(values: list[float] | array[Any]) -> dict[str, Any]:
    """Compute summary quantiles for numeric sequences."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    sorted_vals = sorted(values)

    def _pct(q: float) -> float:
        idx = q * (n - 1)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return float(sorted_vals[lo])
        frac = idx - lo
        return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)

    return {
        "n": n,
        "min": round(float(sorted_vals[0]), 2),
        "p05": round(_pct(0.05), 2),
        "p25": round(_pct(0.25), 2),
        "p50": round(_pct(0.50), 2),
        "p75": round(_pct(0.75), 2),
        "p95": round(_pct(0.95), 2),
        "p99": round(_pct(0.99), 2),
        "max": round(float(sorted_vals[-1]), 2),
    }


def _delay_stats(delays: list[float] | array[Any]) -> dict[str, Any]:
    """Compute write-delay quantiles and threshold fractions."""
    stats = _quantiles(delays)
    n = stats["n"]
    if n == 0:
        return stats
    le_60 = sum(1 for d in delays if d <= 60.0)
    le_300 = sum(1 for d in delays if d <= 300.0)
    ge_9000 = sum(1 for d in delays if d >= 9000.0)
    stats["pct_le_60s"] = round(100.0 * le_60 / n, 2)
    stats["pct_le_300s"] = round(100.0 * le_300 / n, 2)
    stats["pct_ge_9000s"] = round(100.0 * ge_9000 / n, 2)
    return stats


class _ReservoirTracker:
    """Bounded-memory tracker for high-frequency wearable streams."""

    def __init__(self, seed: int = 42) -> None:
        self.count = 0
        self.min_day: int | None = None
        self.max_day: int | None = None
        self.active_days: set[int] = set()
        self.units: Counter[str] = Counter()
        self.categories: Counter[str] = Counter()
        self.delays: list[float] = []
        self._rng = random.Random(seed)

    def add(
        self,
        day_ord: int,
        unit: str,
        delay_sec: float | None,
        category_val: str | None = None,
    ) -> None:
        """Record a single sample using reservoir sampling for delays."""
        self.count += 1
        if self.min_day is None or day_ord < self.min_day:
            self.min_day = day_ord
        if self.max_day is None or day_ord > self.max_day:
            self.max_day = day_ord
        self.active_days.add(day_ord)
        if unit:
            self.units[unit] += 1
        if category_val is not None:
            self.categories[category_val] += 1
        if delay_sec is not None:
            if len(self.delays) < _RESERVOIR_SIZE:
                self.delays.append(delay_sec)
            else:
                j = self._rng.randint(0, self.count - 1)
                if j < _RESERVOIR_SIZE:
                    self.delays[j] = delay_sec


class _GlucoseSourceBucket:
    """Exact tracker for a single Blood Glucose source."""

    def __init__(self) -> None:
        self.count = 0
        self.min_day: int | None = None
        self.max_day: int | None = None
        self.active_days: set[int] = set()
        self.units: Counter[str] = Counter()
        self.epochs: array[int] = array("q")
        self.values_mgdl: array[float] = array("d")
        self.delays: array[float] = array("d")

    def add(
        self,
        start_epoch: int,
        day_ord: int,
        unit: str,
        value_mgdl: float,
        delay_sec: float | None,
    ) -> None:
        """Record one blood glucose sample."""
        self.count += 1
        if self.min_day is None or day_ord < self.min_day:
            self.min_day = day_ord
        if self.max_day is None or day_ord > self.max_day:
            self.max_day = day_ord
        self.active_days.add(day_ord)
        self.units[unit or "unknown"] += 1
        self.epochs.append(start_epoch)
        self.values_mgdl.append(value_mgdl)
        if delay_sec is not None:
            self.delays.append(delay_sec)


class _InsulinSourceBucket:
    """Exact tracker for a single Insulin Delivery source."""

    def __init__(self) -> None:
        self.count = 0
        self.min_day: int | None = None
        self.max_day: int | None = None
        self.active_days: set[int] = set()
        self.units: Counter[str] = Counter()
        self.reason_counts: Counter[str] = Counter()
        self.metadata_keys: set[str] = set()
        self.epochs: array[int] = array("q")
        self.durations_sec: array[float] = array("d")
        self.delays: array[float] = array("d")

    def add(
        self,
        start_epoch: int,
        end_epoch: int,
        day_ord: int,
        unit: str,
        reason_bucket: str,
        meta_keys: list[str],
        delay_sec: float | None,
    ) -> None:
        """Record one insulin delivery event."""
        self.count += 1
        if self.min_day is None or day_ord < self.min_day:
            self.min_day = day_ord
        if self.max_day is None or day_ord > self.max_day:
            self.max_day = day_ord
        self.active_days.add(day_ord)
        self.units[unit or "unknown"] += 1
        self.reason_counts[reason_bucket] += 1
        self.metadata_keys.update(meta_keys)
        self.epochs.append(start_epoch)
        self.durations_sec.append(float(max(0, end_epoch - start_epoch)))
        if delay_sec is not None:
            self.delays.append(delay_sec)


class _WorkoutBucket:
    """Tracker for workouts grouped by (activity_type, source_name)."""

    def __init__(self) -> None:
        self.count = 0
        self.min_day: int | None = None
        self.max_day: int | None = None
        self.durations_min: list[float] = []
        self.total_kcal = 0.0
        self.kcal_records = 0

    def add(
        self,
        day_ord: int,
        duration_min: float | None,
        kcal: float | None,
    ) -> None:
        """Record one workout session."""
        self.count += 1
        if self.min_day is None or day_ord < self.min_day:
            self.min_day = day_ord
        if self.max_day is None or day_ord > self.max_day:
            self.max_day = day_ord
        if duration_min is not None:
            self.durations_min.append(duration_min)
        if kcal is not None:
            self.total_kcal += kcal
            self.kcal_records += 1


@contextmanager
def _open_xml_stream(input_path: Path) -> Iterator[tuple[BinaryIO, int]]:
    """Open export.xml directly or stream it from export.zip."""
    if input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            candidates = [
                info
                for info in zf.infolist()
                if info.filename.endswith("export.xml")
                and not info.filename.endswith("export_cda.xml")
            ]
            if not candidates:
                raise FileNotFoundError(
                    f"No export.xml entry found inside {input_path}"
                )
            info = candidates[0]
            with zf.open(info, "r") as stream:
                yield stream, info.file_size
    else:
        size_bytes = input_path.stat().st_size
        with input_path.open("rb") as stream:
            yield stream, size_bytes


def _classify_insulin_reason(raw_reason: str | None) -> str:
    """Map HKMetadataKeyInsulinDeliveryReason values to readable buckets."""
    if raw_reason is None or raw_reason == "":
        return "unspecified"
    norm = raw_reason.strip().lower()
    if norm in {"1", "basal"}:
        return "basal (1)"
    if norm in {"2", "bolus"}:
        return "bolus (2)"
    return f"other ({raw_reason.strip()})"


def _compute_gaps(
    sorted_epochs: list[int], thresholds_sec: tuple[int, ...]
) -> dict[str, Any]:
    """Count gaps exceeding each threshold on a sorted epoch sequence."""
    counts = {f"gt_{t}s": 0 for t in thresholds_sec}
    max_gap_sec = 0
    for i in range(1, len(sorted_epochs)):
        gap = sorted_epochs[i] - sorted_epochs[i - 1]
        if gap > max_gap_sec:
            max_gap_sec = gap
        for t in thresholds_sec:
            if gap > t:
                counts[f"gt_{t}s"] += 1
    return {
        "counts": counts,
        "max_gap_hours": round(max_gap_sec / 3600.0, 2),
    }


def _compute_within_source_dups(sorted_epochs: list[int]) -> int:
    """Count consecutive timestamps within 30 seconds inside one source."""
    dups = 0
    for i in range(1, len(sorted_epochs)):
        if sorted_epochs[i] - sorted_epochs[i - 1] <= 30:
            dups += 1
    return dups


def _compute_pairwise_bg_overlaps(
    bg_buckets: dict[str, _GlucoseSourceBucket],
) -> list[dict[str, Any]]:
    """Compute timestamp overlap (+-60s / +-150s) across BG sources."""
    prepared: dict[str, tuple[list[int], list[float]]] = {}
    for src, bucket in bg_buckets.items():
        pairs = sorted(zip(bucket.epochs, bucket.values_mgdl))
        prepared[src] = ([p[0] for p in pairs], [p[1] for p in pairs])

    names = sorted(prepared.keys())
    overlaps: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            src_a, src_b = names[i], names[j]
            ep_a, val_a = prepared[src_a]
            ep_b, val_b = prepared[src_b]
            if len(ep_a) > len(ep_b):
                src_a, src_b = src_b, src_a
                ep_a, val_a, ep_b, val_b = ep_b, val_b, ep_a, val_a

            matched_60 = 0
            matched_150 = 0
            agree_1 = 0
            n_b = len(ep_b)
            for idx_a, t_a in enumerate(ep_a):
                pos = bisect.bisect_left(ep_b, t_a)
                best_dt = None
                best_dv = None
                for cand in (pos - 1, pos):
                    if 0 <= cand < n_b:
                        dt = abs(ep_b[cand] - t_a)
                        if best_dt is None or dt < best_dt:
                            best_dt = dt
                            best_dv = abs(val_b[cand] - val_a[idx_a])
                if best_dt is not None and best_dt <= 150:
                    matched_150 += 1
                    if best_dt <= 60:
                        matched_60 += 1
                    if best_dv is not None and best_dv <= 1.0:
                        agree_1 += 1

            denom = min(len(ep_a), len(ep_b))
            pct = round(100.0 * matched_150 / denom, 2) if denom > 0 else 0.0
            overlaps.append(
                {
                    "source_a": src_a,
                    "source_b": src_b,
                    "matched_60s": matched_60,
                    "matched_150s": matched_150,
                    "value_agree_1mgdl": agree_1,
                    "overlap_pct_of_smaller": pct,
                }
            )
    return overlaps


def _recommend_bg_priority(
    source_rows: list[dict[str, Any]],
) -> list[str]:
    """Rank BG sources: real-time Trio first, delayed Dexcom next, others."""

    def _rank_key(row: dict[str, Any]) -> tuple[int, float, int]:
        name_l = row["source_name"].lower()
        p50 = row["delay_sec"].get("p50", 999999.0)
        if "trio" in name_l or "loop" in name_l:
            tier = 0
        elif "dexcom" in name_l or "libre" in name_l:
            tier = 1
        else:
            tier = 2
        return (tier, float(p50), -int(row["count"]))

    return [r["source_name"] for r in sorted(source_rows, key=_rank_key)]


def audit_export(input_path: str | Path) -> dict[str, Any]:
    """Stream-audit Apple Health export.xml and return anonymized summary."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found: {path}")

    t0 = time.perf_counter()
    process = psutil.Process()
    peak_rss_mb = process.memory_info().rss / (1024.0 * 1024.0)

    total_records = 0
    total_workouts = 0
    all_record_types: Counter[str] = Counter()

    bg_buckets: dict[str, _GlucoseSourceBucket] = defaultdict(
        _GlucoseSourceBucket
    )
    insulin_buckets: dict[str, _InsulinSourceBucket] = defaultdict(
        _InsulinSourceBucket
    )
    nutrition_trackers: dict[tuple[str, str], _ReservoirTracker] = defaultdict(
        _ReservoirTracker
    )
    wearable_trackers: dict[tuple[str, str], _ReservoirTracker] = defaultdict(
        _ReservoirTracker
    )
    workout_buckets: dict[tuple[str, str], _WorkoutBucket] = defaultdict(
        _WorkoutBucket
    )

    with _open_xml_stream(path) as (stream, size_bytes):
        context = etree.iterparse(
            stream,
            events=("end",),
            tag=("Record", "Workout"),
            recover=True,
            huge_tree=True,
        )
        for idx, (_, elem) in enumerate(context, start=1):
            if idx % 200_000 == 0:
                rss = process.memory_info().rss / (1024.0 * 1024.0)
                if rss > peak_rss_mb:
                    peak_rss_mb = rss

            tag = elem.tag
            attrib = elem.attrib

            if tag == "Record":
                total_records += 1
                rec_type = attrib.get("type", "Unknown")
                all_record_types[rec_type] += 1

                if rec_type in AUDITED_RECORD_TYPES:
                    start_parsed = parse_hk_timestamp(attrib.get("startDate"))
                    if start_parsed is not None:
                        start_ep, _, day_ord = start_parsed
                        create_parsed = parse_hk_timestamp(
                            attrib.get("creationDate")
                        )
                        delay_sec = (
                            float(create_parsed[0] - start_ep)
                            if create_parsed is not None
                            else None
                        )
                        src = anonymize_source_name(attrib.get("sourceName"))
                        unit = attrib.get("unit", "")

                        if rec_type == BLOOD_GLUCOSE_TYPE:
                            try:
                                raw_val = float(attrib.get("value", "nan"))
                            except ValueError:
                                raw_val = float("nan")
                            if not math.isnan(raw_val):
                                val_mgdl = (
                                    raw_val * 18.0182
                                    if unit.lower() == "mmol/l"
                                    else raw_val
                                )
                                bg_buckets[src].add(
                                    start_ep, day_ord, unit, val_mgdl, delay_sec
                                )

                        elif rec_type == INSULIN_TYPE:
                            end_parsed = parse_hk_timestamp(
                                attrib.get("endDate")
                            )
                            end_ep = (
                                end_parsed[0]
                                if end_parsed is not None
                                else start_ep
                            )
                            meta_keys: list[str] = []
                            raw_reason: str | None = None
                            for child in elem:
                                if child.tag == "MetadataEntry":
                                    k = child.attrib.get("key")
                                    if k:
                                        meta_keys.append(k)
                                        if k in INSULIN_REASON_KEYS:
                                            raw_reason = child.attrib.get(
                                                "value"
                                            )
                            reason = _classify_insulin_reason(raw_reason)
                            insulin_buckets[src].add(
                                start_ep,
                                end_ep,
                                day_ord,
                                unit,
                                reason,
                                meta_keys,
                                delay_sec,
                            )

                        elif rec_type in NUTRITION_TYPES:
                            nutrition_trackers[(rec_type, src)].add(
                                day_ord, unit, delay_sec
                            )

                        elif rec_type in WEARABLE_TYPES:
                            cat = (
                                attrib.get("value")
                                if rec_type.startswith("HKCategory")
                                else None
                            )
                            wearable_trackers[(rec_type, src)].add(
                                day_ord, unit, delay_sec, category_val=cat
                            )

            elif tag == "Workout":
                total_workouts += 1
                start_parsed = parse_hk_timestamp(attrib.get("startDate"))
                if start_parsed is not None:
                    _, _, day_ord = start_parsed
                    act_type = attrib.get("workoutActivityType", "Unknown")
                    src = anonymize_source_name(attrib.get("sourceName"))
                    try:
                        dur_min = (
                            float(attrib["duration"])
                            if "duration" in attrib
                            else None
                        )
                    except ValueError:
                        dur_min = None

                    kcal: float | None = None
                    if "totalEnergyBurned" in attrib:
                        try:
                            kcal = float(attrib["totalEnergyBurned"])
                        except ValueError:
                            kcal = None
                    if kcal is None:
                        for child in elem:
                            if (
                                child.tag == "WorkoutStatistics"
                                and child.attrib.get("type")
                                == "HKQuantityTypeIdentifierActiveEnergyBurned"
                                and "sum" in child.attrib
                            ):
                                try:
                                    kcal = float(child.attrib["sum"])
                                except ValueError:
                                    kcal = None
                                break

                    workout_buckets[(act_type, src)].add(day_ord, dur_min, kcal)

            # Critical memory release for multi-GB XML files
            elem.clear(keep_tail=False)
            parent = elem.getparent()
            if parent is not None:
                while elem.getprevious() is not None:
                    del parent[0]

    rss = process.memory_info().rss / (1024.0 * 1024.0)
    if rss > peak_rss_mb:
        peak_rss_mb = rss
    elapsed_sec = round(time.perf_counter() - t0, 2)

    # Assemble Blood Glucose summary
    bg_source_rows: list[dict[str, Any]] = []
    all_bg_epochs: list[int] = []
    for src, b in sorted(bg_buckets.items()):
        sorted_ep = sorted(b.epochs)
        all_bg_epochs.extend(sorted_ep)
        bg_source_rows.append(
            {
                "source_name": src,
                "count": b.count,
                "units": dict(b.units),
                "start_date": _ordinal_to_iso(b.min_day),
                "end_date": _ordinal_to_iso(b.max_day),
                "active_days": len(b.active_days),
                "within_source_dups_30s": _compute_within_source_dups(
                    sorted_ep
                ),
                "delay_sec": _delay_stats(b.delays),
            }
        )

    all_bg_epochs.sort()
    bg_gaps_raw = _compute_gaps(all_bg_epochs, (900, 1800, 7200, 21600, 86400))
    bg_gaps = {
        "gt_15m": bg_gaps_raw["counts"]["gt_900s"],
        "gt_30m": bg_gaps_raw["counts"]["gt_1800s"],
        "gt_2h": bg_gaps_raw["counts"]["gt_7200s"],
        "gt_6h": bg_gaps_raw["counts"]["gt_21600s"],
        "gt_24h": bg_gaps_raw["counts"]["gt_86400s"],
        "max_gap_hours": bg_gaps_raw["max_gap_hours"],
    }

    # Assemble Insulin Delivery summary
    ins_reason_totals: Counter[str] = Counter()
    ins_meta_keys: set[str] = set()
    ins_sources: list[dict[str, Any]] = []
    all_ins_epochs: list[int] = []
    for src, b in sorted(insulin_buckets.items()):
        ins_reason_totals.update(b.reason_counts)
        ins_meta_keys.update(b.metadata_keys)
        all_ins_epochs.extend(b.epochs)
        ins_sources.append(
            {
                "source_name": src,
                "count": b.count,
                "units": dict(b.units),
                "start_date": _ordinal_to_iso(b.min_day),
                "end_date": _ordinal_to_iso(b.max_day),
                "active_days": len(b.active_days),
                "reasons": dict(b.reason_counts),
                "duration_sec": _quantiles(b.durations_sec),
                "delay_sec": _delay_stats(b.delays),
            }
        )
    all_ins_epochs.sort()
    ins_gaps_raw = _compute_gaps(all_ins_epochs, (7200, 21600, 86400))
    ins_gaps = {
        "gt_2h": ins_gaps_raw["counts"]["gt_7200s"],
        "gt_6h": ins_gaps_raw["counts"]["gt_21600s"],
        "gt_24h": ins_gaps_raw["counts"]["gt_86400s"],
        "max_gap_hours": ins_gaps_raw["max_gap_hours"],
    }

    # Assemble Nutrition & Wearable summaries
    nutrition_summary = _summarize_trackers(nutrition_trackers)
    wearable_summary = _summarize_trackers(wearable_trackers)

    workout_rows: list[dict[str, Any]] = []
    for (act_type, src), wb in sorted(
        workout_buckets.items(), key=lambda x: -x[1].count
    ):
        dur_q = _quantiles(wb.durations_min)
        workout_rows.append(
            {
                "activity_type": act_type,
                "source_name": src,
                "count": wb.count,
                "start_date": _ordinal_to_iso(wb.min_day),
                "end_date": _ordinal_to_iso(wb.max_day),
                "median_duration_min": dur_q.get("p50", 0.0),
                "p90_duration_min": dur_q.get("p95", 0.0),
                "total_kcal": round(wb.total_kcal, 1),
                "kcal_records": wb.kcal_records,
            }
        )

    return {
        "scan": {
            "input_name": path.name,
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
            "elapsed_sec": elapsed_sec,
            "peak_rss_mb": round(peak_rss_mb, 2),
            "total_records": total_records,
            "total_workouts": total_workouts,
            "distinct_record_types": len(all_record_types),
            "top_record_types": all_record_types.most_common(15),
        },
        "blood_glucose": {
            "total_count": sum(b.count for b in bg_buckets.values()),
            "sources": bg_source_rows,
            "pairwise_overlaps": _compute_pairwise_bg_overlaps(bg_buckets),
            "merged_gaps": bg_gaps,
            "recommended_priority": _recommend_bg_priority(bg_source_rows),
        },
        "insulin_delivery": {
            "total_count": sum(b.count for b in insulin_buckets.values()),
            "sources": ins_sources,
            "reason_counts": dict(ins_reason_totals),
            "metadata_keys": sorted(ins_meta_keys),
            "gaps": ins_gaps,
        },
        "nutrition": nutrition_summary,
        "wearable": wearable_summary,
        "workouts": {
            "total_count": total_workouts,
            "by_type": workout_rows,
        },
    }


def _summarize_trackers(
    trackers: dict[tuple[str, str], _ReservoirTracker],
) -> dict[str, Any]:
    """Aggregate per-(type, source) reservoir trackers into summary dicts."""
    by_type: dict[str, dict[str, Any]] = {}
    for (rec_type, src), tr in sorted(trackers.items()):
        entry = by_type.setdefault(
            rec_type,
            {"count": 0, "sources": []},
        )
        entry["count"] += tr.count
        entry["sources"].append(
            {
                "source_name": src,
                "count": tr.count,
                "units": dict(tr.units),
                "start_date": _ordinal_to_iso(tr.min_day),
                "end_date": _ordinal_to_iso(tr.max_day),
                "active_days": len(tr.active_days),
                "delay_sec": _delay_stats(tr.delays),
                "categories": dict(tr.categories),
            }
        )
    return by_type


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render anonymized Phase 0 Apple Health audit Markdown report."""
    scan = summary["scan"]
    bg = summary["blood_glucose"]
    ins = summary["insulin_delivery"]
    nut = summary["nutrition"]
    wear = summary["wearable"]
    workouts = summary["workouts"]

    lines: list[str] = [
        "# Phase 0 — Apple Health `export.xml` Streaming Audit",
        "",
        "> **Privacy & Anonymization Notice:** Generated strictly via "
        "streaming `lxml.etree.iterparse`. Contains zero raw timestamps "
        "(`HH:MM:SS`), zero physiological rows, and scrubbed device owner "
        "names (`<Owner>'s ...`).",
        "",
        "## 1. Streaming Scan Telemetry",
        f"- **Input file:** `{scan['input_name']}` ({scan['size_mb']:.2f} MB)",
        f"- **Elapsed runtime:** {scan['elapsed_sec']:.2f} s",
        f"- **Peak RSS memory:** {scan['peak_rss_mb']:.2f} MB",
        f"- **Total `<Record>` elements:** {scan['total_records']:,}",
        f"- **Total `<Workout>` elements:** {scan['total_workouts']:,}",
        f"- **Distinct record types:** {scan['distinct_record_types']}",
        "",
        "## 2. Blood Glucose (`HKQuantityTypeIdentifierBloodGlucose`)",
        f"- **Total samples:** {bg['total_count']:,}",
        f"- **Proposed Phase 1 Source Priority:** "
        f"`{' > '.join(bg['recommended_priority'])}`",
        "",
        "| Source | Count | Units | Date Span | Active Days | "
        "Dups (<=30s) | Delay p50 (s) | Delay p95 (s) | % <=60s | % >=9000s |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in bg["sources"]:
        d = s["delay_sec"]
        units_str = ", ".join(f"{k}:{v:,}" for k, v in s["units"].items())
        lines.append(
            f"| {s['source_name']} | {s['count']:,} | {units_str} | "
            f"{s['start_date']} to {s['end_date']} | {s['active_days']:,} | "
            f"{s['within_source_dups_30s']:,} | {d.get('p50', 'N/A')} | "
            f"{d.get('p95', 'N/A')} | {d.get('pct_le_60s', 'N/A')}% | "
            f"{d.get('pct_ge_9000s', 'N/A')}% |"
        )

    lines.extend(["", "### 2.1 Cross-Source Overlap & Duplication"])
    if bg["pairwise_overlaps"]:
        lines.extend(
            [
                "| Source A | Source B | Matched (+-60s) | Matched (+-150s) "
                "| Value Agree (<=1 mg/dL) | Overlap % (smaller) |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for o in bg["pairwise_overlaps"]:
            lines.append(
                f"| {o['source_a']} | {o['source_b']} | "
                f"{o['matched_60s']:,} | {o['matched_150s']:,} | "
                f"{o['value_agree_1mgdl']:,} | "
                f"{o['overlap_pct_of_smaller']}% |"
            )
    else:
        lines.append("- Single glucose source; no cross-source overlap.")

    gaps = bg["merged_gaps"]
    lines.extend(
        [
            "",
            "### 2.2 Merged Glucose Timeline Gaps",
            f"- `>15m`: {gaps['gt_15m']:,} | `>30m`: {gaps['gt_30m']:,} | "
            f"`>2h`: {gaps['gt_2h']:,} | `>6h`: {gaps['gt_6h']:,} | "
            f"`>24h`: {gaps['gt_24h']:,} | Max gap: {gaps['max_gap_hours']} h",
            "",
            "## 3. Insulin Delivery "
            "(`HKQuantityTypeIdentifierInsulinDelivery`)",
            f"- **Total samples:** {ins['total_count']:,}",
            f"- **Reason breakdown (`HKMetadataKeyInsulinDeliveryReason`):** "
            f"{ins['reason_counts']}",
            f"- **Observed metadata keys:** "
            f"`{', '.join(ins['metadata_keys']) or 'None'}`",
            f"- **Insulin gaps:** `>2h`: {ins['gaps']['gt_2h']:,} | "
            f"`>6h`: {ins['gaps']['gt_6h']:,} | "
            f"`>24h`: {ins['gaps']['gt_24h']:,} | "
            f"Max gap: {ins['gaps']['max_gap_hours']} h",
            "",
            "| Source | Count | Units | Date Span | Active Days | "
            "Reasons | Dur p50 (s) | Delay p50 (s) | Delay p95 (s) |",
            "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for s in ins["sources"]:
        units_str = ", ".join(f"{k}:{v:,}" for k, v in s["units"].items())
        d = s["delay_sec"]
        dur = s["duration_sec"]
        lines.append(
            f"| {s['source_name']} | {s['count']:,} | {units_str} | "
            f"{s['start_date']} to {s['end_date']} | {s['active_days']:,} | "
            f"{s['reasons']} | {dur.get('p50', 'N/A')} | "
            f"{d.get('p50', 'N/A')} | {d.get('p95', 'N/A')} |"
        )

    lines.extend(["", "## 4. Carbohydrates & Nutrition"])
    if nut:
        lines.extend(
            [
                "| Record Type | Source | Count | Units | Date Span | "
                "Active Days | Delay p50 (s) |",
                "| --- | --- | ---: | --- | --- | ---: | ---: |",
            ]
        )
        for rec_type, info in sorted(nut.items()):
            for s in info["sources"]:
                units_str = ", ".join(
                    f"{k}:{v:,}" for k, v in s["units"].items()
                )
                lines.append(
                    f"| `{rec_type}` | {s['source_name']} | {s['count']:,} | "
                    f"{units_str} | {s['start_date']} to {s['end_date']} | "
                    f"{s['active_days']:,} | "
                    f"{s['delay_sec'].get('p50', 'N/A')} |"
                )
    else:
        lines.append("- No dietary nutrition records found.")

    lines.extend(["", "## 5. Wearable Context & Workouts"])
    if wear:
        lines.extend(
            [
                "| Record Type | Source | Count | Units | Date Span | "
                "Active Days | Delay p50 (s) | Delay p95 (s) |",
                "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for rec_type, info in sorted(wear.items()):
            for s in info["sources"]:
                units_str = (
                    ", ".join(f"{k}:{v:,}" for k, v in s["units"].items())
                    or "-"
                )
                d = s["delay_sec"]
                lines.append(
                    f"| `{rec_type}` | {s['source_name']} | {s['count']:,} | "
                    f"{units_str} | {s['start_date']} to {s['end_date']} | "
                    f"{s['active_days']:,} | {d.get('p50', 'N/A')} | "
                    f"{d.get('p95', 'N/A')} |"
                )
    else:
        lines.append("- No wearable records found.")

    lines.extend(
        [
            "",
            f"### 5.1 Workouts (Total: {workouts['total_count']:,})",
        ]
    )
    if workouts["by_type"]:
        lines.extend(
            [
                "| Activity Type | Source | Count | Date Span | "
                "Median Dur (min) | Total kcal |",
                "| --- | --- | ---: | --- | ---: | ---: |",
            ]
        )
        for w in workouts["by_type"][:25]:
            lines.append(
                f"| `{w['activity_type']}` | {w['source_name']} | "
                f"{w['count']:,} | {w['start_date']} to {w['end_date']} | "
                f"{w['median_duration_min']} | {w['total_kcal']:,.1f} |"
            )

    lines.append("")
    return "\n".join(lines)


def _discover_default_input() -> Path:
    """Locate default local Apple Health export if --input is omitted."""
    candidates = [
        Path("data_local/apple_health_export/export.xml"),
        Path("data_local/export.xml"),
        Path("data_local/export.zip"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "No export.xml or export.zip found under data_local/"
    )


def main() -> None:
    """CLI entrypoint for Phase 0 Apple Health streaming audit."""
    parser = argparse.ArgumentParser(
        description="Streaming Apple Health export.xml audit (Phase 0)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to export.xml or export.zip",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("data_local/reports/00_HEALTH_EXPORT_AUDIT_PRIVATE.md"),
        help="Output Markdown path (defaults to data_local/reports/)",
    )
    args = parser.parse_args()

    in_path = args.input or _discover_default_input()
    summary = audit_export(in_path)
    md = render_markdown_report(summary)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    scan = summary["scan"]
    print(
        f"Audit complete: {scan['total_records']:,} records, "
        f"{scan['total_workouts']:,} workouts in {scan['elapsed_sec']:.2f}s "
        f"(peak RSS {scan['peak_rss_mb']:.2f} MB) -> {args.output_md}"
    )


if __name__ == "__main__":
    main()
