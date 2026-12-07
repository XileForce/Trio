"""Bi-temporal availability scenarios and point-in-time CGM resolution."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AvailabilityScenario:
    """Configurable data-availability scenario preserving source provenance."""

    scenario_id: str
    label: str
    is_simulated: bool = False
    cgm_delay_sec: int = 0
    bolus_delay_sec: int = 0
    basal_end_delay_sec: int = 0
    meal_delay_sec: int = 0
    wearable_delay_sec: int = 0
    workout_end_delay_sec: int = 0
    sleep_end_delay_sec: int = 0
    use_recorded_creation_only: bool = False
    require_completed_interval: bool = False
    context_dropout_frac: float = 0.0
    dropout_seed: int = 42
    correlated_gap_block_sec: int = 0
    correlated_gap_frac: float = 0.0
    assumption_tag: str = "SIMULATED_ASSUMPTION_NOT_DEVICE_VERIFIED"


SCENARIO_A_ORACLE = AvailabilityScenario(
    scenario_id="A_ORACLE",
    label="ORACLE_AVAILABILITY_RESEARCH_ONLY",
    is_simulated=False,
)

SCENARIO_B_CONSERVATIVE_HK = AvailabilityScenario(
    scenario_id="B_CONSERVATIVE_HK",
    label="CONSERVATIVE_HISTORICAL_HEALTHKIT",
    is_simulated=False,
    use_recorded_creation_only=True,
    require_completed_interval=True,
)

SCENARIO_C1_NEAR_RT = AvailabilityScenario(
    scenario_id="C1_NEAR_RT",
    label="SIMULATED_LATENCY_SENSITIVITY",
    is_simulated=True,
    cgm_delay_sec=60,
    bolus_delay_sec=300,
    basal_end_delay_sec=600,
    meal_delay_sec=120,
    wearable_delay_sec=300,
    workout_end_delay_sec=300,
    sleep_end_delay_sec=1800,
    require_completed_interval=True,
)

SCENARIO_C2_MODERATE_DELAY = AvailabilityScenario(
    scenario_id="C2_MODERATE_DELAY",
    label="SIMULATED_LATENCY_SENSITIVITY",
    is_simulated=True,
    cgm_delay_sec=300,
    bolus_delay_sec=900,
    basal_end_delay_sec=900,
    meal_delay_sec=300,
    wearable_delay_sec=900,
    workout_end_delay_sec=900,
    sleep_end_delay_sec=3600,
    require_completed_interval=True,
)

SCENARIO_C3_DEXCOM_3H_EMBARGO = AvailabilityScenario(
    scenario_id="C3_DEXCOM_3H_EMBARGO",
    label="SIMULATED_LATENCY_SENSITIVITY",
    is_simulated=True,
    cgm_delay_sec=10800,
    bolus_delay_sec=900,
    basal_end_delay_sec=900,
    meal_delay_sec=300,
    wearable_delay_sec=900,
    workout_end_delay_sec=900,
    sleep_end_delay_sec=3600,
    require_completed_interval=True,
)

SCENARIO_C4_INTERMITTENT_CTX = AvailabilityScenario(
    scenario_id="C4_INTERMITTENT_CTX",
    label="SIMULATED_LATENCY_SENSITIVITY",
    is_simulated=True,
    cgm_delay_sec=60,
    bolus_delay_sec=300,
    basal_end_delay_sec=600,
    meal_delay_sec=120,
    wearable_delay_sec=300,
    workout_end_delay_sec=300,
    sleep_end_delay_sec=1800,
    require_completed_interval=True,
    context_dropout_frac=0.30,
)

SCENARIO_C5_CORRELATED_GAPS = AvailabilityScenario(
    scenario_id="C5_CORRELATED_GAPS",
    label="SIMULATED_CORRELATED_GAPS_NOT_DEVICE_VERIFIED",
    is_simulated=True,
    cgm_delay_sec=180,
    bolus_delay_sec=600,
    basal_end_delay_sec=900,
    meal_delay_sec=300,
    wearable_delay_sec=600,
    workout_end_delay_sec=600,
    sleep_end_delay_sec=3600,
    require_completed_interval=True,
    context_dropout_frac=0.10,
    correlated_gap_block_sec=7200,
    correlated_gap_frac=0.15,
)

DEFAULT_SCENARIOS: dict[str, AvailabilityScenario] = {
    "A_ORACLE": SCENARIO_A_ORACLE,
    "B_CONSERVATIVE_HK": SCENARIO_B_CONSERVATIVE_HK,
    "C1_NEAR_RT": SCENARIO_C1_NEAR_RT,
    "C2_MODERATE_DELAY": SCENARIO_C2_MODERATE_DELAY,
    "C3_DEXCOM_3H_EMBARGO": SCENARIO_C3_DEXCOM_3H_EMBARGO,
    "C4_INTERMITTENT_CTX": SCENARIO_C4_INTERMITTENT_CTX,
    "C5_CORRELATED_GAPS": SCENARIO_C5_CORRELATED_GAPS,
}


def build_stable_prediction_grid(
    t_start_utc: int, t_end_utc: int, step_sec: int = 300
) -> np.ndarray:
    """Build 5-min prediction grid independent of canonical CGM arrival."""
    if t_end_utc < t_start_utc or step_sec <= 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(t_start_utc, t_end_utc + 1, step_sec, dtype=np.int64)


def resolve_point_in_time_cgm(
    cgm_raw: dict[str, list[Any]],
    available_utc_col: list[int],
    cutoff_t: int,
    window_sec: int = 86400,
) -> tuple[
    list[int], list[float], list[str], list[float], list[int], list[bool]
]:
    """Resolve visible CGM readings at cutoff_t without future replacement."""
    import bisect

    events = cgm_raw["event_utc"]
    vals = cgm_raw["glucose_mgdl"]
    srcs = cgm_raw["source_name"]
    prios = cgm_raw["source_priority"]
    lhs = cgm_raw["local_hour"]
    dows = cgm_raw["day_of_week"]
    tzs = cgm_raw["is_tz_shift"]

    hi = bisect.bisect_right(events, cutoff_t)
    lo = bisect.bisect_left(events, cutoff_t - window_sec)

    # Collect visible records at t, deduplicating +-150s ONLY among visible rows
    vis: list[tuple[int, int, float, str, float, int, bool]] = []
    for j in range(lo, hi):
        av = available_utc_col[j]
        if av >= 0 and av <= cutoff_t:
            vis.append(
                (
                    int(events[j]),
                    int(prios[j]),
                    float(vals[j]),
                    str(srcs[j]),
                    float(lhs[j]),
                    int(dows[j]),
                    bool(tzs[j]),
                )
            )
    if not vis:
        return [], [], [], [], [], []

    kept: list[tuple[int, int, float, str, float, int, bool]] = []
    for rec in vis:
        if not kept or rec[0] - kept[-1][0] > 150:
            kept.append(rec)
        else:
            # Replace only if higher priority is ALREADY visible at t
            if rec[1] < kept[-1][1]:
                kept[-1] = rec

    out_t = [r[0] for r in kept]
    out_v = [r[2] for r in kept]
    out_s = [r[3] for r in kept]
    out_lh = [r[4] for r in kept]
    out_dow = [r[5] for r in kept]
    out_tz = [r[6] for r in kept]
    return out_t, out_v, out_s, out_lh, out_dow, out_tz


def _deterministic_keep_record(
    record_key: str,
    event_ts: int,
    seed: int,
    drop_frac: float,
    block_sec: int = 0,
    block_drop_frac: float = 0.0,
) -> bool:
    """Stable record-identity & correlated-block dropout (prefix-invariant)."""
    if block_sec > 0 and block_drop_frac > 0.0:
        blk_id = event_ts // block_sec
        bh = hashlib.blake2b(
            f"blk:{seed}:{blk_id}".encode("utf-8"), digest_size=4
        ).digest()
        if (int.from_bytes(bh, "little") / 4294967296.0) < block_drop_frac:
            return False
    if drop_frac <= 0.0:
        return True
    h = hashlib.blake2b(
        f"{seed}:{record_key}".encode("utf-8"), digest_size=4
    ).digest()
    return (int.from_bytes(h, "little") / 4294967296.0) >= drop_frac


def apply_availability_scenario(
    tables: dict[str, dict[str, list[Any]]],
    scenario: AvailabilityScenario,
) -> dict[str, dict[str, list[Any]]]:
    """Project tables under an availability scenario without mutating raw."""
    out = {k: dict(v) for k, v in tables.items()}
    assumption = (
        f"{scenario.label}|{scenario.assumption_tag}"
        if scenario.is_simulated
        else scenario.label
    )

    def _set_avail(
        tbl: dict[str, list[Any]],
        new_av: list[int],
        src_label: str,
        conf: str,
    ) -> None:
        tbl["available_utc"] = new_av
        n = len(new_av)
        tbl["availability_source"] = [src_label] * n
        tbl["availability_confidence"] = [conf] * n
        tbl["availability_assumption"] = [assumption] * n

    # 1. CGM (cgm_raw if present, plus cgm)
    for key in ("cgm_raw", "cgm"):
        if key not in out:
            continue
        tbl = out[key]
        evs = tbl["event_utc"]
        recs = tbl.get("record_created_utc", tbl.get("hk_creation_utc", evs))
        if scenario.use_recorded_creation_only:
            av = [
                max(int(e), int(c)) if int(c) >= 0 else -1
                for e, c in zip(evs, recs)
            ]
            _set_avail(tbl, av, "record_created_utc", "medium")
        elif scenario.is_simulated:
            av = [int(e) + scenario.cgm_delay_sec for e in evs]
            _set_avail(tbl, av, "simulated_cgm_delay", "simulated")
        else:
            av = [int(e) for e in evs]
            _set_avail(tbl, av, "oracle_event_utc", "oracle")

    # 2. Insulin
    if "insulin" in out:
        tbl = out["insulin"]
        sts = tbl["start_utc"]
        ens = tbl.get("event_end_utc", tbl["end_utc"])
        recs = tbl.get("record_created_utc", tbl.get("hk_creation_utc", ens))
        reasons = tbl["delivery_reason"]
        av_ins: list[int] = []
        for st, en, rc, rs in zip(sts, ens, recs, reasons):
            if scenario.use_recorded_creation_only:
                if int(rc) < 0:
                    av_ins.append(-1)
                else:
                    av_ins.append(max(int(en), int(rc)))
            elif scenario.is_simulated:
                if rs == "basal":
                    av_ins.append(int(en) + scenario.basal_end_delay_sec)
                else:
                    av_ins.append(int(st) + scenario.bolus_delay_sec)
            else:
                av_ins.append(int(st))
        _set_avail(
            tbl,
            av_ins,
            "record_created_utc"
            if scenario.use_recorded_creation_only
            else ("simulated" if scenario.is_simulated else "oracle_start_utc"),
            "medium"
            if scenario.use_recorded_creation_only
            else ("simulated" if scenario.is_simulated else "oracle"),
        )

    # 3. Meals
    if "meals" in out:
        tbl = out["meals"]
        evs = tbl["event_utc"]
        recs = tbl.get("record_created_utc", tbl.get("hk_creation_utc", evs))
        if scenario.use_recorded_creation_only:
            av = [
                max(int(e), int(c)) if int(c) >= 0 else -1
                for e, c in zip(evs, recs)
            ]
        elif scenario.is_simulated:
            av = [int(e) + scenario.meal_delay_sec for e in evs]
        else:
            av = [int(e) for e in evs]
        _set_avail(tbl, av, assumption, "scenario")

    # 4. Wearables
    if "wearables" in out:
        tbl = out["wearables"]
        sts = tbl["start_utc"]
        ens = tbl.get("event_end_utc", tbl["end_utc"])
        recs = tbl.get("record_created_utc", tbl.get("hk_creation_utc", ens))
        rts = tbl["record_type"]
        srcs = tbl.get("source_name", [""] * len(sts))
        av_w: list[int] = []
        has_drop = (
            scenario.context_dropout_frac > 0.0
            or scenario.correlated_gap_frac > 0.0
        )
        for rt, st, en, rc, src in zip(rts, sts, ens, recs, srcs):
            if has_drop and not _deterministic_keep_record(
                f"w:{rt}:{st}:{en}:{src}",
                int(st),
                scenario.dropout_seed,
                scenario.context_dropout_frac,
                scenario.correlated_gap_block_sec,
                scenario.correlated_gap_frac,
            ):
                av_w.append(-1)
                continue
            is_sleep_or_rhr = rt in {
                "HKCategoryTypeIdentifierSleepAnalysis",
                "HKQuantityTypeIdentifierRestingHeartRate",
            }
            if scenario.use_recorded_creation_only:
                av_w.append(max(int(en), int(rc)) if int(rc) >= 0 else -1)
            elif scenario.is_simulated:
                if is_sleep_or_rhr:
                    av_w.append(int(en) + scenario.sleep_end_delay_sec)
                else:
                    av_w.append(int(en) + scenario.wearable_delay_sec)
            else:
                if is_sleep_or_rhr:
                    av_w.append(max(int(en), int(rc)))
                else:
                    av_w.append(int(st))
        _set_avail(tbl, av_w, assumption, "scenario")

    # 5. Workouts
    if "workouts" in out:
        tbl = out["workouts"]
        sts = tbl["start_utc"]
        ens = tbl.get("event_end_utc", tbl["end_utc"])
        recs = tbl.get("record_created_utc", tbl.get("hk_creation_utc", ens))
        wtypes = tbl.get("activity_type", [""] * len(sts))
        av_wk: list[int] = []
        has_drop = (
            scenario.context_dropout_frac > 0.0
            or scenario.correlated_gap_frac > 0.0
        )
        for st, en, rc, wt in zip(sts, ens, recs, wtypes):
            if has_drop and not _deterministic_keep_record(
                f"wk:{wt}:{st}:{en}",
                int(st),
                scenario.dropout_seed + 17,
                scenario.context_dropout_frac,
                scenario.correlated_gap_block_sec,
                scenario.correlated_gap_frac,
            ):
                av_wk.append(-1)
                continue
            if scenario.use_recorded_creation_only:
                av_wk.append(max(int(en), int(rc)) if int(rc) >= 0 else -1)
            elif scenario.is_simulated:
                av_wk.append(int(en) + scenario.workout_end_delay_sec)
            else:
                av_wk.append(int(st))
        _set_avail(tbl, av_wk, assumption, "scenario")

    return out
