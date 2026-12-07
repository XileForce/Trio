"""Evidence-backed engineering acceptance gates (never unconditional PASS)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from ml_research.privacy import assert_private_output_path, scan_staged_or_file

REQUIRED_ACCEPTANCE_DOMAINS: tuple[str, ...] = (
    "privacy_enforcement",
    "leakage_tests",
    "cache_correctness",
    "artifact_roundtrip",
    "manifest_validation",
    "insulin_quality",
    "trio_isolation",
)


def evaluate_engineering_acceptance(
    evidence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate 7 engineering acceptance domains -> PASS/BLOCKED/UNVERIFIED."""
    domain_results: dict[str, dict[str, Any]] = {}
    blocked: list[str] = []
    unverified: list[str] = []

    for dom in REQUIRED_ACCEPTANCE_DOMAINS:
        rec = evidence.get(dom)
        if rec is None or rec.get("status") == "UNVERIFIED":
            domain_results[dom] = {
                "status": "UNVERIFIED",
                "detail": "No verification evidence supplied.",
            }
            unverified.append(dom)
        elif rec.get("passed") is True and rec.get("status") == "PASS":
            domain_results[dom] = {
                "status": "PASS",
                "detail": str(rec.get("detail", "Verified")),
            }
        else:
            domain_results[dom] = {
                "status": "BLOCKED",
                "detail": str(rec.get("detail", "Check failed")),
            }
            blocked.append(dom)

    if blocked:
        overall = "BLOCKED"
    elif unverified:
        overall = "UNVERIFIED"
    else:
        overall = "PASS"

    return {
        "overall_status": overall,
        "domains": domain_results,
        "blocked_domains": blocked,
        "unverified_domains": unverified,
    }


def check_trio_isolation_git(repo_root: str | Path) -> dict[str, Any]:
    """Verify Trio/, LoopKit/, and .github/ are untouched vs main."""
    try:
        out = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "diff",
                "main",
                "--name-only",
                "--",
                "Trio/",
                "LoopKit/",
                ".github/",
            ],
            text=True,
        ).strip()
        if out:
            return {
                "status": "BLOCKED",
                "passed": False,
                "detail": f"Protected Trio/workflow files modified: {out}",
            }
        return {
            "status": "PASS",
            "passed": True,
            "detail": "0 files modified in Trio/, LoopKit/, .github/ vs main.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "UNVERIFIED",
            "passed": False,
            "detail": f"Git isolation check failed: {exc}",
        }


def check_privacy_containment_live() -> dict[str, Any]:
    """Verify runtime resolved-path guard and staged-file scanner work."""
    try:
        blocked_traversal = False
        try:
            assert_private_output_path("data_local/../docs/leak.md")
        except PermissionError:
            blocked_traversal = True
        v = scan_staged_or_file("aegis-research/docs/03_PRIVATE.md")
        if blocked_traversal and v:
            return {
                "status": "PASS",
                "passed": True,
                "detail": (
                    "Path-traversal containment and private-filename "
                    "scanner verified."
                ),
            }
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": "Privacy guard failed self-check.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "BLOCKED",
            "passed": False,
            "detail": str(exc),
        }


def render_engineering_acceptance_md(acc: dict[str, Any]) -> str:
    """Format evidence-backed engineering acceptance report."""
    lines = [
        "# Phase 1.3 — Evidence-Backed Engineering Acceptance Report",
        "",
        f"- **Overall Engineering Acceptance (Gate 1A):** "
        f"`{acc['overall_status']}`",
        "",
        "| Domain | Status | Evidence Detail |",
        "| --- | --- | --- |",
    ]
    for dom in REQUIRED_ACCEPTANCE_DOMAINS:
        info = acc["domains"][dom]
        lines.append(f"| `{dom}` | `{info['status']}` | {info['detail']} |")
    lines.append("")
    return "\n".join(lines)
