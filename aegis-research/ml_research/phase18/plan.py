"""Prespecified Wave 2 jobs. Optimization runs are not selectors.

History and density jobs share the calibration period and the stride-1
holdout. Learning-rate, weight-decay, seed, duration, weighting, and
context-length jobs are sensitivity checks.
"""

from __future__ import annotations

from typing import Any

HISTORY_STRATEGIES: tuple[str, ...] = (
    "recent_60d",
    "recent_3m",
    "recent_6m",
    "recent_12m",
    "full",
)
DENSITY_STRIDES: tuple[int, ...] = (6, 3)
CONTROL_SEED = 42
CONTROL_LR = 1e-3
CONTROL_WD = 1e-4


def _job(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "seed": CONTROL_SEED,
        "learning_rate": CONTROL_LR,
        "weight_decay": CONTROL_WD,
        "row_weighting": "uniform",
        "loss_reduction": "pooled",
        "dropout_augment": False,
        "target_mode": "absolute",
        "context_length": 288,
        "adaptation": False,
        "force_epochs": None,
        "eligible": False,
        "batch_size": 256,
    }
    base.update(fields)
    base["run_id"] = _run_id(base)
    return base


def _run_id(job: dict[str, Any]) -> str:
    parts = [
        str(job["architecture"]),
        str(job["role"]),
        str(job.get("strategy", "na")),
        f"s{int(job.get('stride', 1))}",
        f"c{int(job['context_length'])}",
        f"seed{int(job['seed'])}",
        f"lr{job['learning_rate']}",
        f"wd{job['weight_decay']}",
        str(job["row_weighting"]),
        "drop" if job["dropout_augment"] else "nodrop",
        str(job["target_mode"]),
        "adapt" if job["adaptation"] else "fit",
    ]
    if job.get("force_epochs"):
        parts.append(f"epochs{int(job['force_epochs'])}")
    return "-".join(parts).replace(".", "p")


def neural_jobs() -> list[dict[str, Any]]:
    """LSTM history, density, adaptation, and sensitivity jobs."""
    jobs: list[dict[str, Any]] = []
    for strategy in HISTORY_STRATEGIES:
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="history",
                strategy=strategy,
                stride=1,
                contract="contextual",
                eligible=True,
            )
        )
    jobs.append(
        _job(
            architecture="lstm_contextual",
            family="lstm_contextual",
            role="history",
            strategy="full_then_recent_60d",
            stride=1,
            contract="contextual",
            adaptation=True,
            eligible=True,
        )
    )
    for stride in DENSITY_STRIDES:
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="density",
                strategy="recent_6m",
                stride=stride,
                contract="contextual",
                eligible=True,
            )
        )
    for learning_rate in (3e-4, 3e-3):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="optimization",
                strategy="recent_60d",
                stride=1,
                contract="contextual",
                learning_rate=learning_rate,
            )
        )
    for weight_decay in (0.0, 1e-3):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="optimization",
                strategy="recent_60d",
                stride=1,
                contract="contextual",
                weight_decay=weight_decay,
            )
        )
    for seed in (7, 99):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="optimization",
                strategy="recent_60d",
                stride=1,
                contract="contextual",
                seed=seed,
            )
        )
    jobs.append(
        _job(
            architecture="lstm_contextual",
            family="lstm_contextual",
            role="optimization",
            strategy="recent_60d",
            stride=1,
            contract="contextual",
            force_epochs=8,
        )
    )
    for weighting, reduction in (
        ("uniform", "per_row"),
        ("recency", "per_row"),
    ):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="optimization",
                strategy="full",
                stride=6,
                contract="contextual",
                row_weighting=weighting,
                loss_reduction=reduction,
            )
        )
    for strategy in ("recent_60d", "recent_6m", "full"):
        jobs.append(
            _job(
                architecture="lstm_cgm",
                family="lstm_cgm",
                role="history",
                strategy=strategy,
                stride=1,
                contract="cgm_only",
                eligible=True,
            )
        )
        jobs.append(
            _job(
                architecture="lstm_short_delta",
                family="lstm_short_delta",
                role="history",
                strategy=strategy,
                stride=1,
                contract="contextual",
                target_mode="delta",
                eligible=True,
            )
        )
    for strategy in ("recent_60d", "recent_6m"):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual_dropout",
                role="robustness_train",
                strategy=strategy,
                stride=1,
                contract="contextual",
                dropout_augment=True,
                eligible=False,
            )
        )
    for context in (96, 144):
        jobs.append(
            _job(
                architecture="lstm_contextual",
                family="lstm_contextual",
                role="context_length",
                strategy="recent_60d",
                stride=1,
                contract="contextual",
                context_length=context,
            )
        )
    return jobs


def patchtst_jobs() -> list[dict[str, Any]]:
    """Published challenger at context 96. Windows are rebuilt, not sliced."""
    specs = (
        ("recent_60d", 1, "history", True),
        ("recent_6m", 3, "history", True),
        ("full", 6, "history", True),
    )
    jobs: list[dict[str, Any]] = []
    for strategy, stride, role, eligible in specs:
        jobs.append(
            _job(
                architecture="patchtst_contextual",
                family="patchtst_contextual",
                role=role,
                strategy=strategy,
                stride=stride,
                contract="contextual",
                context_length=96,
                eligible=eligible,
                batch_size=128,
            )
        )
    return jobs


def lightgbm_jobs() -> list[dict[str, Any]]:
    """Practical densities. Histories longer than 60 days use stride 6."""
    jobs: list[dict[str, Any]] = []
    for contract in ("contextual", "cgm_only"):
        jobs.append(
            _job(
                architecture=f"lightgbm_{contract}",
                family=f"lightgbm_{contract}",
                role="history",
                strategy="recent_60d",
                stride=1,
                contract=contract,
                context_length=0,
                eligible=True,
                batch_size=0,
            )
        )
        for stride in (3, 6):
            jobs.append(
                _job(
                    architecture=f"lightgbm_{contract}",
                    family=f"lightgbm_{contract}",
                    role="density",
                    strategy="recent_60d",
                    stride=stride,
                    contract=contract,
                    context_length=0,
                    eligible=True,
                    batch_size=0,
                )
            )
        for strategy in ("recent_3m", "recent_6m", "recent_12m", "full"):
            jobs.append(
                _job(
                    architecture=f"lightgbm_{contract}",
                    family=f"lightgbm_{contract}",
                    role="history",
                    strategy=strategy,
                    stride=6,
                    contract=contract,
                    context_length=0,
                    eligible=True,
                    batch_size=0,
                )
            )
    jobs.append(
        _job(
            architecture="lightgbm_contextual",
            family="lightgbm_contextual",
            role="history",
            strategy="full_then_recent_60d",
            stride=6,
            contract="contextual",
            context_length=0,
            adaptation=True,
            eligible=True,
            batch_size=0,
        )
    )
    return jobs


def epoch_budget(n_fit: int, job: dict[str, Any]) -> tuple[int, int]:
    forced = job.get("force_epochs")
    if forced:
        epochs = int(forced)
        return epochs, epochs
    if n_fit <= 20000:
        return 12, 3
    if n_fit <= 80000:
        return 8, 2
    return 5, 2
