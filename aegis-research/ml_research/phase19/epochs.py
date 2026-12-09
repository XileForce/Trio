"""Atomic Phase 1.9 epochs.

``phase19_baseline_epoch`` is the restored Phase 1.8 portfolio.
Rejected graphs are copied only into
``phase19_rejected_challengers`` and are not the selected portfolio.
Prior epochs are hashed before and after publication and are not
opened for writing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml_research.manifest import sha256_file
from ml_research.phase17.freeze import hash_tree
from ml_research.phase17.provenance_cache import current_dependency_versions
from ml_research.phase18.freeze import inspect_prior_epoch, tree_digest
from ml_research.privacy import assert_private_output_path

BASELINE_EPOCH = "phase19_baseline_epoch"
REJECTED_EPOCH = "phase19_rejected_challengers"
MANIFEST_NAME = "freeze_manifest.json"
FREEZE_VERSION = "phase1.9_v1"
BROAD_GRAPH_SHA256 = (
    "4d78b91185d5af97a63420db15587dea3bcd58fe9bb7a6a9774153d72aee483a"
)
RECENT_GRAPH_SHA256 = (
    "cfe2fc2751c6c98a990a90aba29efcc7b0e1bd7af568407f6f13aa732b5efa19"
)
REJECTED_GRAPH_SHA256 = (
    "53fe621b0e86b083b519e536df4ce61a17b1b15d468810e9df73f1bdc1386557"
)
LSTM_FILE_SHA256 = (
    "7da5f40d4bf7b68f3770961463e23c1c984fef03d3a2009066d9b043a84d5d23"
)
LSTM_STATE_SHA256 = (
    "82794ee97ea6984f8bb638a06bb64e14e6a574fbac678f1d4171294b664186cf"
)
BLEND_SHA256 = (
    "df43e4463c16ab62ce1d815b045c154fcd77761f9f138d70c70b05f8cf760a6c"
)
CALIBRATION_SHA256 = (
    "8e4c15bd3fecbeffd4f9844ee45a7241653f34a44f8351e2346e6ccd766e5e8e"
)
PRIOR_EPOCHS: tuple[str, ...] = (
    "data_local/freeze/phase15_epoch",
    "data_local/freeze/phase16_epoch",
    "data_local/freeze/phase17_epoch",
    "models_local/frozen_phase1_3",
    "models_local/epochs/phase1_4_selected_research_candidates",
    "models_local/phase18_epoch",
)
EXPECTED_PRIOR_SHA256 = {
    "data_local/freeze/phase15_epoch": (
        "1b6ef1482b1f03e80cd0a557c49a5d046c111435096528f433ed55adaaa707e7"
    ),
    "data_local/freeze/phase16_epoch": (
        "aa01e41dbc62682afa735da006c44c597f63a53fdde8efa6c80d9290ec6071d4"
    ),
    "data_local/freeze/phase17_epoch": (
        "ec7a866f1877d1b2fa9b8ed1e256a6e33f5e685fc9bd01c8704b198cf402df93"
    ),
    "models_local/frozen_phase1_3": (
        "9dcff190bce0c8c248a4f8bc7b7199a1931a3baa23f0e052ddf75d8f53973529"
    ),
    "models_local/epochs/phase1_4_selected_research_candidates": (
        "80d890e581236eeea1e48da46344d82a520b4c8197b768d53d7bad77a992c8f8"
    ),
    "models_local/phase18_epoch": (
        "1af7d0191613ec901b653b077dd868545e78acbd9866d006dd983431c7cbfb2a"
    ),
}
PROTECTED_NAMES = frozenset(
    {
        "phase15_epoch",
        "phase16_epoch",
        "phase17_epoch",
        "phase18_epoch",
        "frozen_phase1_3",
        "phase1_4_selected_research_candidates",
        "phase13",
        "phase14",
    }
)


class EpochContractError(ValueError):
    """The epoch contract or a prior-epoch hash is not usable."""


def challenger_label() -> dict[str, Any]:
    """Rejected research artifacts are not the retained portfolio."""
    return {
        "epoch_id": REJECTED_EPOCH,
        "role": "rejected_research_challenger",
        "adopted": False,
        "selected_portfolio": False,
        "retained_portfolio": False,
        "gate_verdict": "REJECT",
        "decision": "RETAIN_EXISTING_FEATURE_SET",
        "not_the_retained_portfolio": True,
    }


def assert_challenger_not_selected(label: dict[str, Any]) -> None:
    """Refuse a rejected graph that claims the baseline identity."""
    if label.get("epoch_id") == BASELINE_EPOCH:
        raise EpochContractError(
            "A rejected challenger cannot use the baseline epoch id."
        )
    if label.get("adopted") is True or label.get("selected_portfolio") is True:
        raise EpochContractError(
            "A rejected challenger is not the selected portfolio."
        )
    if label.get("retained_portfolio") is True:
        raise EpochContractError(
            "A rejected challenger is not the retained portfolio."
        )


def verify_prior_epochs(research_root: Path) -> dict[str, Any]:
    """Hash sealed epochs. This function does not write into them."""
    report: dict[str, Any] = {}
    failed: list[str] = []
    for relative in PRIOR_EPOCHS:
        path = research_root / relative
        inspected = inspect_prior_epoch(path, research_root)
        expected = EXPECTED_PRIOR_SHA256[relative]
        digest = inspected.get("content_sha256")
        matches = digest == expected and inspected["passed"]
        report[relative] = {
            "present": inspected["present"],
            "passed": bool(matches),
            "content_sha256": digest,
            "expected_sha256": expected,
            "file_count": inspected["file_count"],
        }
        if not matches:
            failed.append(relative)
    return {"epochs": report, "passed": not failed, "failed": failed}


def seal_synthetic_epoch(dest: Path) -> dict[str, Any]:
    """Public CI fixture. It is not the personalized portfolio."""
    if dest.name in PROTECTED_NAMES or dest.name == BASELINE_EPOCH:
        raise EpochContractError("Refusing to seal over a protected epoch.")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Refusing to reuse {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    identity = {
        "weight_class": "synthetic_engineering",
        "distinguished_from_personalized": True,
        "retained_portfolio": False,
        "horizon": 1,
        "ensemble": {"weights": [0.5, 0.5], "scheme": "equal"},
    }
    schema = {"names": ["lag0"], "width": 1, "contract": "synthetic"}
    calibration = {
        "offsets": [0.0],
        "floor": [1.0],
        "holdout_used_for_fit": False,
    }
    eligibility = {
        "missing_insulin_is_not_zero": True,
        "live_alerts": False,
        "historical_holdout_is_prospective": False,
    }
    _write_json(dest / "portfolio_identity.json", identity)
    _write_json(dest / "feature_schema.json", schema)
    _write_json(dest / "calibration.json", calibration)
    _write_json(dest / "eligibility.json", eligibility)
    body = {
        "epoch_id": "phase19_synthetic_fixture",
        "freeze_version": "phase1.9_synthetic_v1",
        "weight_class": "synthetic_engineering",
        "retained_portfolio": False,
        "distinguished_from_personalized": True,
        "prohibited_for_treatment": True,
        "files": hash_tree(dest),
        "phone_export": "NOT_PERFORMED",
    }
    _write_json(dest / MANIFEST_NAME, body)
    return body


def publish_baseline_epoch(research_root: str | Path) -> dict[str, Any]:
    """Copy the restored portfolio into a new local epoch."""
    root = Path(research_root)
    prior = verify_prior_epochs(root)
    if not prior["passed"]:
        raise EpochContractError(
            "Prior epoch content check failed: " + ", ".join(prior["failed"])
        )
    final = assert_private_output_path(root / "models_local" / BASELINE_EPOCH)
    rejected = assert_private_output_path(
        root / "models_local" / REJECTED_EPOCH
    )
    if final.exists() or rejected.exists():
        raise FileExistsError("Refusing to overwrite a Phase 1.9 epoch.")
    rejected_digest = _publish_rejected(root, rejected)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _head_commit(root)
    staging = root / "models_local" / f".{BASELINE_EPOCH}.{os.getpid()}.partial"
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")
    try:
        _stage_baseline(root, staging, prior, created, commit, rejected_digest)
        os.replace(staging, final)
    except Exception:
        if staging.exists() and not final.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    again = verify_prior_epochs(root)
    if not again["passed"]:
        raise EpochContractError("Publishing changed a prior epoch.")
    for name, item in again["epochs"].items():
        before = prior["epochs"][name]["content_sha256"]
        if item["content_sha256"] != before:
            raise EpochContractError(f"Prior epoch digest changed: {name}")
    manifest_sha = sha256_file(final / MANIFEST_NAME)
    return {
        "epoch_id": BASELINE_EPOCH,
        "manifest_sha256": manifest_sha,
        "freeze_created_utc": created,
        "code_commit": commit,
        "rejected_epoch_id": REJECTED_EPOCH,
        "rejected_content_sha256": rejected_digest,
        "prior_epochs_unchanged": True,
        "retained_portfolio": True,
    }


def _publish_rejected(root: Path, final: Path) -> str:
    label = challenger_label()
    assert_challenger_not_selected(label)
    staging = root / "models_local" / f".{REJECTED_EPOCH}.{os.getpid()}.partial"
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")
    wave3 = root / "models_local" / "phase19_wave3"
    try:
        staging.mkdir(parents=True)
        _require_hash(
            wave3 / "epoch_inputs" / "selected_combined" / "graph.json",
            REJECTED_GRAPH_SHA256,
        )
        _copy_tree(
            wave3 / "epoch_inputs" / "selected_combined",
            staging / "enhanced_lightgbm",
        )
        for name in ("b_contextual", "b_cgm", "hybrid_c"):
            _copy_tree(wave3 / name, staging / name)
        _copy_file(
            wave3 / "ensembles" / "weights.json",
            staging / "ensembles" / "weights.json",
        )
        calibration = staging / "calibration"
        for name in (
            "enhanced_lgbm_plus_hybrid.npz",
            "enhanced_lightgbm.npz",
            "feature_lstm.npz",
            "hybrid_lstm.npz",
        ):
            _copy_file(wave3 / "calibration" / name, calibration / name)
        _write_json(staging / "rejection.json", label)
        files = hash_tree(staging)
        manifest = {
            **label,
            "freeze_version": FREEZE_VERSION,
            "prohibited_for_treatment": True,
            "files": files,
            "phone_export": "NOT_PERFORMED",
        }
        _write_json(staging / MANIFEST_NAME, manifest)
        os.replace(staging, final)
    except Exception:
        if staging.exists() and not final.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return tree_digest(final)


def _stage_baseline(
    root: Path,
    staging: Path,
    prior: dict[str, Any],
    created: str,
    commit: str,
    rejected_digest: str,
) -> None:
    wave3 = root / "models_local" / "phase19_wave3"
    inputs = wave3 / "epoch_inputs"
    _require_hash(inputs / "broad_full_s6" / "graph.json", BROAD_GRAPH_SHA256)
    _require_hash(
        inputs / "recent_60d_s1" / "graph.json", RECENT_GRAPH_SHA256
    )
    _require_hash(inputs / "baseline_lstm" / "model.pt", LSTM_FILE_SHA256)
    _require_hash(wave3 / "baseline_blend_weights.npy", BLEND_SHA256)
    _require_hash(
        wave3 / "calibration" / "equal_weight_baseline.npz",
        CALIBRATION_SHA256,
    )
    sidecar = json.loads(
        (inputs / "baseline_lstm" / "model.sidecar.json").read_text(
            encoding="utf-8"
        )
    )
    if sidecar.get("weight_sha256") != LSTM_STATE_SHA256:
        raise EpochContractError("LSTM state hash does not match.")
    graph = json.loads(
        (inputs / "broad_full_s6" / "graph.json").read_text(encoding="utf-8")
    )
    names = list(graph["feature_names"])
    if len(names) != 72:
        raise EpochContractError("Baseline feature width is not 72.")
    if len(sidecar.get("names") or []) != 19:
        raise EpochContractError("LSTM channel count is not 19.")
    staging.mkdir(parents=True)
    _copy_tree(inputs / "broad_full_s6", staging / "lightgbm" / "broad_full_s6")
    _copy_tree(
        inputs / "recent_60d_s1", staging / "lightgbm" / "recent_60d_s1"
    )
    _copy_file(
        inputs / "baseline_lstm" / "model.pt", staging / "lstm" / "model.pt"
    )
    _copy_file(
        inputs / "baseline_lstm" / "model.sidecar.json",
        staging / "lstm" / "model.sidecar.json",
    )
    _copy_file(
        wave3 / "baseline_blend_weights.npy",
        staging / "ensemble" / "parent_blend_weights.npy",
    )
    _copy_file(
        wave3 / "calibration" / "equal_weight_baseline.npz",
        staging / "calibration" / "equal_weight_baseline.npz",
    )
    phase18 = root / "models_local" / "phase18_epoch"
    boundary = json.loads(
        (phase18 / MANIFEST_NAME).read_text(encoding="utf-8")
    )["last_inspected_boundary"]
    eligibility_path = (
        root / "models_local" / "phase18_wave3" / "eligibility.json"
    )
    eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
    extra = json.loads(
        (wave3 / "eligibility.json").read_text(encoding="utf-8")
    )
    eligibility.update(extra)
    calibration = _calibration_json(
        wave3 / "calibration" / "equal_weight_baseline.npz"
    )
    identity = _identity(names, sidecar)
    schema = {
        "names": names,
        "width": 72,
        "contract": "phase18_masked_feature_matrix_v1",
        "lstm_channels": list(sidecar["names"]),
        "lstm_contract": "phase17_sequence_v1",
        "mobile_candidate_features": [],
    }
    normalization = {
        "channel_stats": sidecar["channel_stats"],
        "target_center": sidecar["target_center"],
        "target_scale": sidecar["target_scale"],
        "names": sidecar["names"],
        "refit": False,
    }
    provenance = {
        "portfolio": "phase18_equal_weight_ensemble_restored",
        "lightgbm": "complete_parent_graphs",
        "ensemble_weights": [0.5, 0.5],
        "feature_gate": "REJECT",
        "decision": "RETAIN_EXISTING_FEATURE_SET",
        "preprocessing": "phase18_masked_feature_matrix_v1",
        "sequence": "phase17_sequence_v1",
        "phone_export": "NOT_PERFORMED",
    }
    _write_json(staging / "portfolio_identity.json", identity)
    _write_json(staging / "feature_schema.json", schema)
    _write_json(staging / "normalization.json", normalization)
    _write_json(staging / "calibration.json", calibration)
    _write_json(staging / "eligibility.json", eligibility)
    _write_json(staging / "provenance.json", provenance)
    label = challenger_label()
    manifest = {
        "epoch_id": BASELINE_EPOCH,
        "freeze_version": FREEZE_VERSION,
        "freeze_created_utc": created,
        "code_commit": commit,
        "dependency_versions": current_dependency_versions(),
        "prohibited_for_treatment": True,
        "weight_class": "actual_personalized",
        "retained_portfolio": True,
        "feature_gate": "REJECT",
        "decision": "RETAIN_EXISTING_FEATURE_SET",
        "identity": "portfolio_identity.json",
        "calibration": "calibration.json",
        "eligibility": "eligibility.json",
        "feature_schema": "feature_schema.json",
        "normalization": "normalization.json",
        "provenance": "provenance.json",
        "ensemble": identity["ensemble"],
        "last_inspected_boundary": boundary,
        "prospective": {
            "gate_1c": "PROSPECTIVE_VALIDATION_PENDING",
            "gate_1c_pass": False,
            "n_eligible_future_observations": 0,
        },
        "rejected_challengers": {
            **label,
            "content_sha256": rejected_digest,
        },
        "prior_epochs": {
            name: {
                "content_sha256": item["content_sha256"],
                "file_count": item["file_count"],
            }
            for name, item in prior["epochs"].items()
        },
        "phone_export": "NOT_PERFORMED",
        "historical_holdout_is_not_prospective": True,
        "files": hash_tree(staging),
    }
    assert_challenger_not_selected(manifest["rejected_challengers"])
    _write_json(staging / MANIFEST_NAME, manifest)


def _identity(names: list[str], sidecar: dict[str, Any]) -> dict[str, Any]:
    return {
        "weight_class": "actual_personalized",
        "retained_portfolio": True,
        "horizon": 48,
        "feature_names": names,
        "lightgbm": {
            "broad": "lightgbm/broad_full_s6",
            "recent": "lightgbm/recent_60d_s1",
            "graph_sha256": {
                "broad_full_s6": BROAD_GRAPH_SHA256,
                "recent_60d_s1": RECENT_GRAPH_SHA256,
            },
        },
        "lstm": {
            "checkpoint": "lstm/model.pt",
            "sidecar": "lstm/model.sidecar.json",
            "file_sha256": LSTM_FILE_SHA256,
            "state_sha256": LSTM_STATE_SHA256,
            "context_length": 288,
            "n_channels": 19,
        },
        "ensemble": {
            "components": ["lightgbm_parent_blend", "lstm"],
            "weights": [0.5, 0.5],
            "scheme": "equal",
            "parent_blend": "ensemble/parent_blend_weights.npy",
            "parent_blend_sha256": BLEND_SHA256,
            "refit": False,
        },
        "preprocessing": {
            "lightgbm": "phase18_masked_feature_matrix_v1",
            "lstm": "phase17_sequence_v1",
            "refit": False,
        },
        "calibration_sha256": CALIBRATION_SHA256,
        "target_center": sidecar.get("target_center"),
        "target_scale": sidecar.get("target_scale"),
    }


def _calibration_json(path: Path) -> dict[str, Any]:
    with np.load(path) as payload:
        offsets = np.asarray(payload["offsets"], dtype=np.float64)
        floor = np.asarray(payload["floor"], dtype=np.float64)
        pads = np.asarray(payload["pads"], dtype=np.float64)
        trajectory = np.asarray(payload["trajectory_pad"], dtype=np.float64)
    return {
        "offsets": offsets.tolist(),
        "floor": floor.tolist(),
        "pads": pads.tolist(),
        "trajectory_pad": float(trajectory.reshape(-1)[0]),
        "applied_pad": "floor",
        "holdout_used_for_fit": False,
        "source_sha256": CALIBRATION_SHA256,
        "refit": False,
    }


def _require_hash(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise EpochContractError(f"Unexpected hash for {path.name}")


def _copy_tree(src: Path, dest: Path) -> None:
    if not src.is_dir():
        raise EpochContractError(f"Missing directory {src.name}")
    dest.mkdir(parents=True, exist_ok=False)
    for path in sorted(item for item in src.rglob("*") if item.is_file()):
        if path.is_symlink():
            raise EpochContractError("Refusing to copy a symlink.")
        _copy_file(path, dest / path.relative_to(src))


def _copy_file(src: Path, dest: Path) -> None:
    if src.is_symlink():
        raise EpochContractError("Refusing to copy a symlink.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    temporary.write_bytes(src.read_bytes())
    os.replace(temporary, dest)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _head_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
    ).strip()


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    result = publish_baseline_epoch(root)
    print(f"epoch_id={result['epoch_id']}")
    print(f"manifest_sha256={result['manifest_sha256']}")
    print(f"code_commit={result['code_commit']}")
    print(f"prior_epochs_unchanged={result['prior_epochs_unchanged']}")
    print(f"rejected_epoch_id={result['rejected_epoch_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
