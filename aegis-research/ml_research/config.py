"""Configuration dataclasses and YAML loader for Project Aegis Phase 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PKPDConfig:
    """Physiological PK/PD curve parameters (Trio Lyumjev ultra-rapid)."""

    insulin_curve: str = "ultra-rapid"
    insulin_peak_min: float = 55.0
    insulin_dia_min: float = 360.0
    carb_peak_min: float = 45.0
    carb_duration_min: float = 180.0
    default_isf_mgdl_per_u: float = 50.0
    default_csf_mgdl_per_g: float = 4.0
    isf_bounds: tuple[float, float] = (15.0, 150.0)
    csf_bounds: tuple[float, float] = (1.5, 15.0)


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train/calibration/holdout split configuration."""

    purge_gap_hours: float = 30.0
    train_frac: float = 0.60
    cal_frac: float = 0.20
    holdout_frac: float = 0.20


@dataclass(frozen=True)
class AbstentionConfig:
    """Mandatory safety abstention thresholds."""

    max_cgm_age_sec: int = 600
    post_gap_trigger_sec: int = 7200
    post_gap_warmup_steps: int = 6
    ood_bg_min: float = 35.0
    ood_bg_max: float = 450.0
    ood_z_max: float = 6.0
    max_pi90_width_mgdl: dict[int, float] = field(
        default_factory=lambda: {15: 120.0, 30: 160.0, 60: 220.0}
    )
    max_pi90_width_track_b: dict[int, float] = field(
        default_factory=lambda: {5: 60.0, 15: 100.0}
    )


@dataclass(frozen=True)
class Phase1Config:
    """Top-level Phase 1 configuration."""

    pkpd: PKPDConfig = field(default_factory=PKPDConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)
    respect_hk_creation_on_cgm: bool = False
    cgm_source_priority: tuple[str, ...] = (
        "Loop",
        "Trio",
        "Dexcom G7",
        "Dexcom G6",
        "Other",
    )


def _to_int_key_dict(raw: dict[Any, Any]) -> dict[int, float]:
    return {int(k): float(v) for k, v in raw.items()}


def load_config(path: str | Path | None = None) -> Phase1Config:
    """Load Phase 1 configuration from YAML, or return defaults."""
    if path is None:
        default_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "phase1_default.yaml"
        )
        if not default_path.exists():
            return Phase1Config()
        path = default_path

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    pkpd_raw = raw.get("pkpd", {})
    splits_raw = raw.get("splits", {})
    abs_raw = raw.get("abstention", {})

    pkpd = PKPDConfig(
        insulin_curve=str(pkpd_raw.get("insulin_curve", "ultra-rapid")),
        insulin_peak_min=float(pkpd_raw.get("insulin_peak_min", 55.0)),
        insulin_dia_min=float(pkpd_raw.get("insulin_dia_min", 360.0)),
        carb_peak_min=float(pkpd_raw.get("carb_peak_min", 45.0)),
        carb_duration_min=float(pkpd_raw.get("carb_duration_min", 180.0)),
        default_isf_mgdl_per_u=float(
            pkpd_raw.get("default_isf_mgdl_per_u", 50.0)
        ),
        default_csf_mgdl_per_g=float(
            pkpd_raw.get("default_csf_mgdl_per_g", 4.0)
        ),
        isf_bounds=tuple(
            float(x) for x in pkpd_raw.get("isf_bounds", (15.0, 150.0))
        ),  # type: ignore[arg-type]
        csf_bounds=tuple(
            float(x) for x in pkpd_raw.get("csf_bounds", (1.5, 15.0))
        ),  # type: ignore[arg-type]
    )
    splits = SplitConfig(
        purge_gap_hours=float(splits_raw.get("purge_gap_hours", 30.0)),
        train_frac=float(splits_raw.get("train_frac", 0.60)),
        cal_frac=float(splits_raw.get("cal_frac", 0.20)),
        holdout_frac=float(splits_raw.get("holdout_frac", 0.20)),
    )
    abstention = AbstentionConfig(
        max_cgm_age_sec=int(abs_raw.get("max_cgm_age_sec", 600)),
        post_gap_trigger_sec=int(abs_raw.get("post_gap_trigger_sec", 7200)),
        post_gap_warmup_steps=int(abs_raw.get("post_gap_warmup_steps", 6)),
        ood_bg_min=float(abs_raw.get("ood_bg_min", 35.0)),
        ood_bg_max=float(abs_raw.get("ood_bg_max", 450.0)),
        ood_z_max=float(abs_raw.get("ood_z_max", 6.0)),
        max_pi90_width_mgdl=_to_int_key_dict(
            abs_raw.get(
                "max_pi90_width_mgdl", {15: 120.0, 30: 160.0, 60: 220.0}
            )
        ),
        max_pi90_width_track_b=_to_int_key_dict(
            abs_raw.get("max_pi90_width_track_b", {5: 60.0, 15: 100.0})
        ),
    )
    prio = tuple(
        str(s)
        for s in raw.get(
            "cgm_source_priority",
            ("Loop", "Trio", "Dexcom G7", "Dexcom G6", "Other"),
        )
    )
    return Phase1Config(
        pkpd=pkpd,
        splits=splits,
        abstention=abstention,
        respect_hk_creation_on_cgm=bool(
            raw.get("respect_hk_creation_on_cgm", False)
        ),
        cgm_source_priority=prio,
    )
