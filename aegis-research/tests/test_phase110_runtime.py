"""Stage invalidation, tier limits, and semantic parity of the speedups."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from ml_research.phase17.neural_trainer import TrainConfig
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.train_loop import pack_rows
from ml_research.phase19.events import match_onsets, match_onsets_reference
from ml_research.phase19.graph import (
    _predict_conditioned,
    _predict_conditioned_reference,
)
from ml_research.phase19.wave3_train import _run_loop
from ml_research.phase110.feature_store import FeatureConflict, FeatureStore
from ml_research.phase110.inference import (
    predict_quantiles,
    predict_quantiles_reference,
)
from ml_research.phase110.normalized import materialize_packs
from ml_research.phase110.stages import (
    AcceptanceRefused,
    StageGraph,
    UpstreamInvalid,
    default_hook,
)
from ml_research.phase110.stats_fast import ScoreWorkspace
from ml_research.phase110.threads import recommend_threads
from ml_research.phase110.tiers import run_tier


def _config() -> dict[str, str]:
    return {
        "snapshot": "s",
        "causal": "c",
        "features": "f",
        "partitions": "p",
        "incumbent": "i",
        "challenger": "h",
        "predictions": "y",
        "ensemble": "e",
        "calibration": "k",
        "metrics": "m",
        "report": "r",
        "acceptance": "a",
    }


def _hook(calls: list[tuple[str, dict[str, str]]]):
    def _run(stage, actions, config):
        calls.append((stage, dict(actions)))
        return default_hook(stage, actions, config)

    return _run


def test_report_metric_and_challenger_invalidation(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    root = tmp_path / "graph"
    graph = StageGraph(
        root, _config(), hooks=_hook(calls), allow_acceptance=True
    )
    first = graph.execute()
    assert first["acceptance"] == "ran"
    assert "training" in first["executed"]

    calls.clear()
    report = _config()
    report["report"] = "rewritten"
    graph = StageGraph(root, report, hooks=_hook(calls), allow_acceptance=True)
    graph.execute()
    assert [stage for stage, _ in calls] == ["evaluation"]
    assert calls[0][1]["metrics"] == "reuse"
    assert calls[0][1]["report"] == "run"

    calls.clear()
    metrics = _config()
    metrics["metrics"] = "other"
    graph = StageGraph(
        root, metrics, hooks=_hook(calls), allow_acceptance=True
    )
    graph.execute()
    assert "predictions" not in [stage for stage, _ in calls]
    assert "training" not in [stage for stage, _ in calls]
    assert calls[0][0] == "evaluation"

    calls.clear()
    challenger = _config()
    challenger["challenger"] = "new-challenger"
    graph = StageGraph(
        root, challenger, hooks=_hook(calls), allow_acceptance=True
    )
    graph.execute()
    training = dict(calls)["training"]
    predictions = dict(calls)["predictions"]
    assert training["incumbent"] == "reuse"
    assert training["challenger"] == "run"
    assert predictions["incumbent"] == "reuse"
    assert predictions["challenger"] == "run"


def test_resume_dry_run_cold_and_acceptance_gate(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    root = tmp_path / "graph"
    config = _config()
    graph = StageGraph(root, config, hooks=_hook(calls), allow_acceptance=False)
    dry = graph.execute(dry_run=True)
    assert dry["executed"] == []
    assert calls == []
    refused = graph.execute()
    assert refused["acceptance"] == "refused"
    assert "acceptance" not in refused["executed"]

    calls.clear()
    config = _config()
    config["incumbent"] = "edited"
    graph = StageGraph(root, config, hooks=_hook(calls), allow_acceptance=False)
    resumed = graph.execute(resume=True)
    assert resumed["executed"][0] == "training"
    assert "source_snapshot" not in resumed["executed"]

    calls.clear()
    cold = graph.execute(cold=True)
    assert cold["executed"][0] == "source_snapshot"
    assert dict(calls)["training"]["incumbent"] == "run"

    empty = StageGraph(
        tmp_path / "empty",
        _config(),
        hooks=_hook(calls),
        allow_acceptance=False,
    )
    try:
        empty.execute(only="predictions")
        raised = False
    except UpstreamInvalid:
        raised = True
    assert raised

    blocked = StageGraph(
        tmp_path / "blocked", _config(), allow_acceptance=False
    )
    try:
        blocked.execute(only="acceptance")
        raised = False
    except AcceptanceRefused:
        raised = True
    assert raised


def test_tiers_refuse_acceptance_until_d(tmp_path: Path) -> None:
    smoke = run_tier("A", tmp_path / "a")
    assert smoke["status"] == "HIT"
    assert smoke["acceptance"] == "refused"
    assert smoke["seconds"] < 30
    warm = run_tier("C", tmp_path / "a")
    assert warm["status"] == "HIT"
    assert warm["trained"] is False
    assert warm["acceptance"] == "refused"
    accepted = run_tier("D", tmp_path / "d")
    assert accepted["acceptance"] == "ran"
    assert "acceptance" in accepted["stages_executed"]


def test_feature_store_is_immutable(tmp_path: Path) -> None:
    store = FeatureStore(tmp_path / "features")
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    digest = store.publish("sequences", values, ["a", "b", "c", "d"])
    again = store.publish("sequences", values, ["a", "b", "c", "d"])
    assert again == digest
    assert len(list((tmp_path / "features").glob("*.npy"))) == 1
    view = store.row_view("sequences", np.array([2, 0]))
    np.testing.assert_array_equal(view, values[[2, 0]])
    try:
        store.publish("sequences", values + 1, ["a", "b", "c", "d"])
        raised = False
    except FeatureConflict:
        raised = True
    assert raised


def test_pack_and_conditioned_predict_match_reference() -> None:
    rng = np.random.default_rng(4)
    names = (
        "glucose",
        "glucose_observed",
        "hr",
        "hr_observed",
    )
    roles = roles_for(names)
    source = rng.normal(size=(24, 8, 4)).astype(np.float32)
    source[:, :, 1] = 1
    source[:, :, 3] = 1
    stats = [
        {"center": 1.0, "scale": 2.0, "method": "zscore"} for _ in names
    ]
    rows = np.array([3, 1, 3, 8], dtype=np.int64)
    packed = materialize_packs(source, rows, names, roles, stats, 8)
    assert packed is not None
    np.testing.assert_array_equal(
        packed.take(rows),
        pack_rows(source, rows, names, roles, stats, 8),
    )
    trained = rng.normal(size=(40, 4))
    booster = lgb.train(
        {
            "objective": "regression",
            "verbosity": -1,
            "num_threads": 1,
            "num_leaves": 4,
        },
        lgb.Dataset(trained, trained[:, 0]),
        num_boost_round=3,
    )
    query = rng.normal(size=(11, 3))
    batched = _predict_conditioned(booster, query)
    looped = _predict_conditioned_reference(booster, query)
    np.testing.assert_array_equal(batched, looped)


def test_event_and_score_parity() -> None:
    rng = np.random.default_rng(5)
    origins = np.arange(300, dtype=np.int64) * 300
    positive = rng.random(300) < 0.2
    episodes = []
    for start in range(0, 280, 7):
        onset = int(origins[start] + int(rng.integers(0, 1200)))
        episodes.append({"start_utc": onset, "end_utc": onset + 2400})
    assert match_onsets(origins, positive, episodes) == match_onsets_reference(
        origins, positive, episodes
    )
    truth = rng.normal(120, 20, size=(80, 48))
    candidate = truth + rng.normal(0, 8, size=truth.shape)
    baseline = truth + rng.normal(0, 9, size=truth.shape)
    times = np.arange(80, dtype=np.int64) * 300
    workspace = ScoreWorkspace(truth, times, n_boot=40, seed=42)
    left = workspace.paired("c", "b", candidate, baseline)
    right = workspace.reference_paired(candidate, baseline)
    assert left["improvement_mgdl"] == right["improvement_mgdl"]
    assert left["intervals"] == right["intervals"]
    assert workspace.summary("c", candidate) == workspace.reference_summary(
        candidate
    )
    assert workspace.horizons("c", candidate) == workspace.reference_horizons(
        candidate
    )
    draws_before = workspace.draw_builds
    builds_before = workspace.row_mae_builds
    workspace.paired("c2", "b", candidate + 1, baseline)
    assert workspace.draw_builds == draws_before
    assert workspace.row_mae_builds == builds_before + 1
    policy = recommend_threads(24)
    assert policy["blas"] + policy["lightgbm"] + policy["torch"] <= 24
    assert min(policy["blas"], policy["lightgbm"], policy["torch"]) >= 1


def test_training_and_inference_match_the_reference() -> None:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            last = features[:, -1, :1] * self.scale
            return last.unsqueeze(1).repeat(1, 4, 3)

    rng = np.random.default_rng(6)
    packed = rng.normal(size=(40, 6, 3)).astype(np.float32)
    device = torch.device("cpu")
    torch.manual_seed(0)
    reference = Tiny()
    fast = Tiny()
    fast.load_state_dict(reference.state_dict())
    ref = predict_quantiles_reference(
        reference, packed, device, use_bf16=False, batch_size=8
    )
    out = predict_quantiles(
        fast, packed, device, use_bf16=False, batch_size=15
    )
    np.testing.assert_array_equal(ref, out)

    targets = rng.normal(size=(40, 4)).astype(np.float32)
    fit = np.arange(0, 30)
    val = np.arange(30, 40)
    names = ("glucose", "glucose_observed", "hr", "hr_observed")
    roles = roles_for(names)
    source = rng.normal(size=(40, 6, len(names))).astype(np.float32)
    source[:, :, 1] = 1
    source[:, :, 3] = 1
    stats = [{"center": 0.0, "scale": 1.0, "method": "zscore"} for _ in names]
    materialized = materialize_packs(
        source, np.arange(40), names, roles, stats, 6
    )
    assert materialized is not None

    def _pack(rows: np.ndarray) -> np.ndarray:
        return pack_rows(source, rows, names, roles, stats, 6)

    config = TrainConfig(
        seed=7,
        max_epochs=2,
        patience=2,
        batch_size=8,
        learning_rate=1e-2,
        weight_decay=0.0,
        loss="pinball",
    )
    torch.manual_seed(1)
    left = Tiny()
    right = Tiny()
    right.load_state_dict(left.state_dict())
    _, info_left = _run_loop(
        left,
        device,
        config,
        fit,
        val,
        targets,
        0.0,
        1.0,
        "left",
        _pack,
        lambda batch, _tab: left(batch),
    )
    _, info_right = _run_loop(
        right,
        device,
        config,
        fit,
        val,
        targets,
        0.0,
        1.0,
        "right",
        materialized.take,
        lambda batch, _tab: right(batch),
    )
    assert info_left["curve"] == info_right["curve"]
    for key, value in left.state_dict().items():
        torch.testing.assert_close(value, right.state_dict()[key])
