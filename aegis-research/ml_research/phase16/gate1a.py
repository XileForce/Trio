"""Execute Gate 1A and keep every domain evidence-backed.

A domain is PASS only when its command exits 0 and the required fields are
present. Missing output stays UNVERIFIED. This module does not invent a pass.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ml_research.acceptance import REQUIRED_ACCEPTANCE_DOMAINS
from ml_research.artifacts import dict_fingerprint
from ml_research.config import load_config
from ml_research.foundation.restoration import (
    assert_epoch_writable,
    validate_restored_probe,
)
from ml_research.manifest import sha256_file
from ml_research.privacy import assert_private_output_path

EVIDENCE_FIELDS: tuple[str, ...] = (
    "domain",
    "commit",
    "working_tree_status",
    "config_hash",
    "env",
    "command",
    "exit_code",
    "test_ids",
    "artifact_hashes",
    "result",
    "known_limitations",
)

_PACKAGES = (
    "numpy",
    "polars",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "torch",
    "chronos-forecasting",
    "pytest",
    "ruff",
)


def research_root() -> Path:
    return Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return research_root().parent


def git_commit(root: Path) -> str:
    out = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    )
    return out.strip()


def git_status(root: Path) -> str:
    out = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"],
        text=True,
    )
    return out.strip()


def config_hash() -> str:
    cfg = dataclasses.asdict(load_config())
    return dict_fingerprint(cfg)


def dependency_versions() -> dict[str, str]:
    found: dict[str, str] = {"python": sys.version.split()[0]}
    for name in _PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "missing"
    return found


def hash_tree(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    hashes: dict[str, str] = {}
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = str(file.relative_to(path)).replace("\\", "/")
        hashes[rel] = sha256_file(file)
    return hashes


def immutable_epoch_paths() -> dict[str, Path]:
    root = research_root()
    return {
        "phase15_epoch": root / "data_local" / "freeze" / "phase15_epoch",
        "phase1_3": root / "models_local" / "frozen_phase1_3",
        "phase1_4": root
        / "models_local"
        / "epochs"
        / "phase1_4_selected_research_candidates",
    }


def _pytest(root: Path, tests: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=line",
        "-p",
        "no:cacheprovider",
        *tests,
    ]


def domain_commands() -> dict[str, list[str]]:
    root = research_root()
    return {
        "privacy_enforcement": _pytest(
            root,
            ["tests/test_privacy.py", "tests/test_phase16_privacy.py"],
        ),
        "leakage_tests": _pytest(
            root,
            [
                "tests/test_causal_leakage.py",
                "tests/test_prefix_invariance.py",
                "tests/test_phase16_sequences.py",
                "tests/test_phase17_sequence_contract.py",
                "tests/test_phase17_chronos_personalization.py",
                "tests/test_phase17_wave2b.py",
                "tests/test_phase17_wave3.py",
                "tests/test_phase18_sequence_parity.py",
            ],
        ),
        "cache_correctness": _pytest(
            root,
            [
                "tests/test_cache_integrity.py",
                "tests/test_artifacts_and_cache.py",
                "tests/test_phase16_tiers.py",
                "tests/test_phase17_provenance_cache.py",
                "tests/test_phase18_cache_contract.py",
            ],
        ),
        "insulin_quality": _pytest(root, ["tests/test_insulin_quality.py"]),
        "manifest_validation": _pytest(
            root, ["tests/test_frozen_serialization.py"]
        ),
    }


def collect_test_ids(command: list[str], cwd: Path) -> list[str]:
    # ``-q`` collapses collection to file counts. Override addopts so the
    # evidence record stores node ids.
    collect = [
        *command[:3],
        "--collect-only",
        "-q",
        "--override-ini",
        "addopts=",
        "--override-ini",
        "console_output_style=classic",
        "-p",
        "no:cacheprovider",
        *command[7:],
    ]
    proc = subprocess.run(
        collect,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    ids: list[str] = []
    for line in (proc.stdout or "").splitlines():
        item = line.strip()
        if "::" in item:
            ids.append(item.split(" ", 1)[0])
    return ids


def run_command(
    command: list[str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def make_record(
    *,
    domain: str,
    commit: str,
    working_tree_status: str,
    cfg_hash: str,
    env: dict[str, str],
    command: list[str],
    exit_code: int | None,
    test_ids: list[str],
    artifact_hashes: dict[str, str],
    result: str,
    known_limitations: list[str],
) -> dict[str, Any]:
    if result not in {"PASS", "UNVERIFIED", "BLOCKED"}:
        raise ValueError(f"Illegal Gate 1A result {result}")
    if result == "PASS" and exit_code not in {0}:
        raise ValueError("Refusing PASS without a zero exit code.")
    if result == "PASS" and exit_code is None:
        raise ValueError("Refusing PASS without an executed command.")
    record = {
        "domain": domain,
        "commit": commit,
        "working_tree_status": working_tree_status,
        "config_hash": cfg_hash,
        "env": env,
        "command": command,
        "exit_code": exit_code,
        "test_ids": test_ids,
        "artifact_hashes": artifact_hashes,
        "result": result,
        "known_limitations": known_limitations,
    }
    missing = [key for key in EVIDENCE_FIELDS if key not in record]
    if missing:
        raise ValueError(f"Evidence record missing {missing}")
    return record


def _context() -> dict[str, Any]:
    root = repo_root()
    return {
        "commit": git_commit(root),
        "working_tree_status": git_status(root),
        "config_hash": config_hash(),
        "env": dependency_versions(),
    }


def verify_restoration() -> dict[str, Any]:
    """Reload the Phase 1.5 probe and prove freeze directories stay put."""
    epochs = immutable_epoch_paths()
    before = {name: hash_tree(path) for name, path in epochs.items()}
    limitations: list[str] = []
    for name, hashes in before.items():
        if not hashes:
            limitations.append(f"{name} directory is absent")
    phase15 = epochs["phase15_epoch"]
    manifest_path = phase15 / "phase15_research_manifest.json"
    probe_status = "UNVERIFIED"
    probe_detail = "phase15 research manifest is absent"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checked = validate_restored_probe(manifest)
        probe_status = str(checked["status"])
        probe_detail = str(checked["detail"])
    refused = False
    try:
        assert_epoch_writable(phase15, "phase15_epoch")
    except FileExistsError:
        refused = True
    after = {name: hash_tree(path) for name, path in epochs.items()}
    unchanged = before == after
    passed = (
        probe_status == "PASS"
        and refused
        and unchanged
        and not limitations
    )
    if not unchanged:
        result = "BLOCKED"
        limitations.append("immutable epoch bytes changed during verification")
    elif passed:
        result = "PASS"
    else:
        result = "UNVERIFIED"
    flat_hashes = {
        f"{epoch}/{name}": digest
        for epoch, files in before.items()
        for name, digest in files.items()
    }
    return {
        "result": result,
        "exit_code": 0 if result == "PASS" else 1,
        "artifact_hashes": flat_hashes,
        "known_limitations": limitations,
        "probe_status": probe_status,
        "probe_detail": probe_detail,
        "overwrite_refused": refused,
        "bytes_unchanged": unchanged,
    }


def verify_manifests() -> dict[str, Any]:
    """Check every Phase 1.5 manifest hash against its bundle file."""
    epoch = immutable_epoch_paths()["phase15_epoch"]
    mismatches: list[str] = []
    checked = 0
    hashes: dict[str, str] = {}
    if not epoch.exists():
        return {
            "result": "UNVERIFIED",
            "exit_code": None,
            "artifact_hashes": {},
            "known_limitations": ["phase15_epoch is absent"],
            "checked": 0,
        }
    for manifest_path in sorted(epoch.glob("*.manifest_v2.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bundle_name = manifest_path.name.replace(
            ".manifest_v2.json", ".bundle.json"
        )
        bundle = manifest_path.with_name(bundle_name)
        digest = sha256_file(bundle) if bundle.exists() else ""
        hashes[bundle_name] = digest
        checked += 1
        if manifest.get("prohibited_for_treatment") is not True:
            mismatches.append(manifest_path.name)
        if manifest.get("artifact_hash") != digest:
            mismatches.append(manifest_path.name)
    result = "PASS" if checked and not mismatches else "UNVERIFIED"
    if mismatches:
        result = "BLOCKED"
    return {
        "result": result,
        "exit_code": 0 if result == "PASS" else 1,
        "artifact_hashes": hashes,
        "known_limitations": [] if checked else ["no manifest_v2 files"],
        "checked": checked,
        "mismatches": mismatches,
    }


def verify_isolation() -> dict[str, Any]:
    root = repo_root()
    baseline = "e7b78a05375f59d3336ec051e341a24c2a91ceac"
    commands = []
    dirty: list[str] = []
    protected = ["Trio/", "LoopKit/", ".github/"]
    for label, ref in (("origin/main", "origin/main"), ("baseline", baseline)):
        args = [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            ref,
            "--",
            *protected,
        ]
        proc = subprocess.run(args, text=True, capture_output=True, check=False)
        commands.append(args)
        if proc.returncode != 0:
            return {
                "result": "UNVERIFIED",
                "exit_code": proc.returncode,
                "command": commands,
                "known_limitations": [
                    proc.stderr.strip() or f"{label} diff failed"
                ],
            }
        names = [line for line in proc.stdout.splitlines() if line.strip()]
        dirty.extend(f"{label}:{name}" for name in names)
    if dirty:
        return {
            "result": "BLOCKED",
            "exit_code": 1,
            "command": commands,
            "known_limitations": dirty,
        }
    return {
        "result": "PASS",
        "exit_code": 0,
        "command": commands,
        "known_limitations": [],
    }


def execute_gate1a() -> dict[str, Any]:
    """Run every Gate 1A domain and return the evidence bundle."""
    ctx = _context()
    root = research_root()
    domains: dict[str, Any] = {}
    commands = domain_commands()
    for domain, command in commands.items():
        test_ids = collect_test_ids(command, root)
        proc = run_command(command, root)
        limitations: list[str] = []
        if proc.returncode != 0:
            tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-500:]
            limitations.append(tail.strip())
        result = "PASS" if proc.returncode == 0 else "BLOCKED"
        domains[domain] = make_record(
            domain=domain,
            commit=ctx["commit"],
            working_tree_status=ctx["working_tree_status"],
            cfg_hash=ctx["config_hash"],
            env=ctx["env"],
            command=command,
            exit_code=proc.returncode,
            test_ids=test_ids,
            artifact_hashes={},
            result=result,
            known_limitations=limitations,
        )
    restoration = verify_restoration()
    domains["artifact_roundtrip"] = make_record(
        domain="artifact_roundtrip",
        commit=ctx["commit"],
        working_tree_status=ctx["working_tree_status"],
        cfg_hash=ctx["config_hash"],
        env=ctx["env"],
        command=["phase16.gate1a.verify_restoration"],
        exit_code=restoration["exit_code"],
        test_ids=[
            "validate_restored_probe",
            "assert_epoch_writable",
            "hash_tree",
        ],
        artifact_hashes=restoration["artifact_hashes"],
        result=restoration["result"],
        known_limitations=list(restoration["known_limitations"]),
    )
    manifests = verify_manifests()
    manifest_record = domains["manifest_validation"]
    if manifests["result"] != "PASS":
        manifest_record["result"] = manifests["result"]
        manifest_record["known_limitations"] = list(
            manifest_record["known_limitations"]
        ) + list(manifests["known_limitations"])
    manifest_record["artifact_hashes"] = manifests["artifact_hashes"]
    if manifest_record["result"] == "PASS" and manifests["result"] != "PASS":
        manifest_record["result"] = manifests["result"]
    isolation = verify_isolation()
    domains["trio_isolation"] = make_record(
        domain="trio_isolation",
        commit=ctx["commit"],
        working_tree_status=ctx["working_tree_status"],
        cfg_hash=ctx["config_hash"],
        env=ctx["env"],
        command=isolation["command"],
        exit_code=isolation["exit_code"],
        test_ids=["git-diff-origin/main", "git-diff-baseline"],
        artifact_hashes={},
        result=isolation["result"],
        known_limitations=isolation["known_limitations"],
    )
    missing = [
        name for name in REQUIRED_ACCEPTANCE_DOMAINS if name not in domains
    ]
    if missing:
        raise RuntimeError(f"Gate 1A did not record {missing}")
    blocked = [k for k, v in domains.items() if v["result"] == "BLOCKED"]
    unverified = [k for k, v in domains.items() if v["result"] == "UNVERIFIED"]
    if blocked:
        overall = "BLOCKED"
    elif unverified:
        overall = "UNVERIFIED"
    else:
        overall = "PASS"
    return {
        "overall_status": overall,
        "baseline_commit": "e7b78a05375f59d3336ec051e341a24c2a91ceac",
        "commit": ctx["commit"],
        "working_tree_status": ctx["working_tree_status"],
        "config_hash": ctx["config_hash"],
        "domains": domains,
    }


def write_evidence(payload: dict[str, Any], path: str | Path) -> Path:
    out = assert_private_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
