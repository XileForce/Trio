"""License eligibility from verified checkpoint metadata.

A teacher is eligible when its checkpoint revision matches metadata that
names a distillation-allowed license. A missing repo in an old name list
is not a refusal. Missing or mismatched metadata is unverified, and a
non-commercial license is refused.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

_METADATA_PATH = Path(__file__).with_name(
    "teacher_checkpoint_metadata.json"
)

# Research models trained in this repository. They are not upstream teachers.
LOCAL_RESEARCH_MODELS = frozenset(
    {
        "lightgbm",
        "lightgbm_only",
        "lightgbm_only_ensemble",
        "patchtst",
        "patchtst_compact",
        "lstm",
        "lstm_compact",
        "persistence",
        "damped",
        "ridge_frozen",
    }
)

FOUNDATION_REPOS = {
    "chronos2_small_full": "autogluon/chronos-2-small",
    "chronos2_small_zeroshot": "autogluon/chronos-2-small",
    "chronos2_small_lora": "autogluon/chronos-2-small",
    "chronos2_14d_lora": "autogluon/chronos-2-small",
    "chronos2_120m": "amazon/chronos-2",
    "chronos3_tiny": "amazon/chronos-3-tiny",
    "chronos3_mini": "amazon/chronos-3-mini",
    "chronos3_mini_cgm": "amazon/chronos-3-mini",
    "chronos3_mini_contextual": "amazon/chronos-3-mini",
    "chronos3_small": "amazon/chronos-3-small",
    "chronos3_base": "amazon/chronos-3-base",
    "chronos3_large": "amazon/chronos-3-large",
    "timesfm_2_5": "google/timesfm-2.5-200m-pytorch",
}

_ALLOWED = frozenset({"apache-2.0", "apache-2", "apache 2.0"})


def load_verified_metadata() -> dict[str, Any]:
    """Read the checked-in card metadata. No network call."""
    payload = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    models = payload.get("models")
    if not isinstance(models, dict) or not models:
        raise RuntimeError("Teacher metadata file has no models.")
    return payload


def _license_text(metadata: Mapping[str, Any]) -> str | None:
    card = metadata.get("cardData") or metadata.get("card_data") or {}
    if isinstance(card, Mapping):
        named = card.get("license") or card.get("license_name")
        if isinstance(named, str) and named.strip():
            return named.strip()
    for key in ("license", "license_name"):
        named = metadata.get(key)
        if isinstance(named, str) and named.strip():
            return named.strip()
    tags = metadata.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            text = str(tag)
            if text.startswith("license:"):
                return text.split(":", 1)[1].strip()
    return None


def _revision(metadata: Mapping[str, Any]) -> str | None:
    for key in ("revision", "sha", "checkpoint_revision"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize(license_id: str) -> str:
    return " ".join(license_id.strip().lower().replace("_", "-").split())


def _noncommercial(license_id: str) -> bool:
    text = _normalize(license_id)
    markers = (
        "non-commercial",
        "noncommercial",
        "cc-by-nc",
        "timesfm-non-commercial",
    )
    return any(marker in text for marker in markers)


def eligibility_from_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Decide eligibility from one checkpoint's metadata mapping."""
    revision = _revision(metadata)
    if expected_revision and revision and revision != expected_revision:
        return {
            "eligible": False,
            "license": _license_text(metadata),
            "revision": revision,
            "status": "REVISION_MISMATCH",
        }
    if expected_revision and not revision:
        return {
            "eligible": False,
            "license": None,
            "revision": None,
            "status": "UNVERIFIED_REVISION",
        }
    license_id = _license_text(metadata)
    if not license_id:
        return {
            "eligible": False,
            "license": None,
            "revision": revision,
            "status": "UNVERIFIED_LICENSE",
        }
    if _noncommercial(license_id):
        return {
            "eligible": False,
            "license": license_id,
            "revision": revision,
            "status": "LICENSE_REFUSES_DISTILLATION",
        }
    allowed = _normalize(license_id) in _ALLOWED
    return {
        "eligible": bool(allowed),
        "license": license_id,
        "revision": revision,
        "status": "ELIGIBLE" if allowed else "LICENSE_NOT_ALLOWED",
    }


def metadata_for_repo(
    repo_id: str,
    *,
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verified card row for ``repo_id``, or the caller-supplied mapping."""
    if override is not None:
        return dict(override)
    models = load_verified_metadata()["models"]
    row = models.get(repo_id)
    if not isinstance(row, dict):
        return {}
    return dict(row)


def license_for_repo(
    repo_id: str,
    *,
    expected_revision: str | None = None,
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Eligibility for one hub repo. An omitted repo is unverified."""
    meta = metadata_for_repo(repo_id, override=override)
    if not meta:
        return {
            "eligible": False,
            "license": None,
            "revision": None,
            "repo": repo_id,
            "status": "UNVERIFIED_LICENSE",
        }
    decision = eligibility_from_metadata(
        meta, expected_revision=expected_revision
    )
    decision["repo"] = repo_id
    return decision


def license_for_teacher_name(
    name: str,
    *,
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map a research teacher name to checkpoint metadata."""
    if name in LOCAL_RESEARCH_MODELS:
        return {
            "eligible": True,
            "license": None,
            "revision": None,
            "repo": None,
            "status": "LOCAL_RESEARCH_MODEL",
            "name": name,
        }
    repo = FOUNDATION_REPOS.get(name, name if "/" in name else None)
    if repo is None:
        return {
            "eligible": False,
            "license": None,
            "revision": None,
            "repo": None,
            "status": "UNVERIFIED_LICENSE",
            "name": name,
        }
    decision = license_for_repo(repo, override=override)
    decision["name"] = name
    return decision


def ensemble_license(members: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """An ensemble is eligible when every foundation member is eligible."""
    checked: list[dict[str, Any]] = []
    eligible = True
    license_id: str | None = None
    for name in members:
        decision = license_for_teacher_name(str(name))
        if decision["status"] == "LOCAL_RESEARCH_MODEL":
            continue
        checked.append(
            {
                "name": str(name),
                "eligible": decision["eligible"],
                "license": decision.get("license"),
                "status": decision["status"],
                "repo": decision.get("repo"),
            }
        )
        if not decision["eligible"]:
            eligible = False
        elif license_id is None and decision.get("license"):
            license_id = str(decision["license"])
    if not checked:
        return {
            "eligible": True,
            "license": None,
            "status": "NO_FOUNDATION_TEACHER",
            "members": [],
        }
    return {
        "eligible": bool(eligible),
        "license": license_id if eligible else None,
        "status": "ELIGIBLE" if eligible else "MEMBER_NOT_ELIGIBLE",
        "members": checked,
    }
