"""Sequential bf16 fits for architectures B and C.

The scored network is the one reloaded from disk. An in-memory fit is
not evaluated. Channel and target scales are fit on the pretrain rows
and frozen for the recent-adaptation pass.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_research.phase16.sequence_challengers import set_torch_seed
from ml_research.phase17.neural_trainer import (
    TrainConfig,
    amp_status,
    release_gpu,
    sequence_loss,
)
from ml_research.phase17.sequence_contract import channel_names_for
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.artifacts import load_checkpoint, save_checkpoint
from ml_research.phase18.plan import epoch_budget
from ml_research.phase18.train_loop import (
    channel_stats_chunked,
    pack_rows,
)
from ml_research.phase19.export_gate import ExportBeforeEvaluationError
from ml_research.phase19.hybrid import (
    HybridLSTM,
    build_feature_enhanced,
    feature_enhanced_spec,
)
from ml_research.phase19.parity import RELOAD_ATOL_MGDL, numerical_parity
from ml_research.phase19.sequence_channels import (
    CONTEXT_STEPS,
    ContemporaneousWindows,
    sequence_names,
    sequence_roles,
)
from ml_research.phase110.inference import predict_matching_reference
from ml_research.phase110.normalized import PackedRows, materialize_packs
from ml_research.phase110.transfers import TransferPool
from ml_research.privacy import assert_private_output_path

ADAPT_EPOCHS = 4
ADAPT_PATIENCE = 2
ADAPT_LR_SCALE = 0.3


def _log(message: str) -> None:
    print(f"[phase19-wave3] {message}", flush=True)


def train_feature_lstm(
    root: Path,
    name: str,
    contract: str,
    windows: ContemporaneousWindows,
    targets: np.ndarray,
    pretrain_fit: np.ndarray,
    pretrain_val: np.ndarray,
    adapt_fit: np.ndarray,
    adapt_val: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Broad pretrain, then recent adaptation, then reload."""
    dest = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / name
    )
    dest.mkdir(parents=True, exist_ok=True)
    names = sequence_names(contract)
    roles = sequence_roles(contract)
    spec = feature_enhanced_spec(contract)
    if (dest / "model.pt").is_file() and (dest / "sealed.json").is_file():
        _log(f"resume sealed {name}")
        model = build_feature_enhanced(contract)
        sidecar = load_checkpoint(dest / "model.pt", model)
        _require_reload(
            model, dest / "model.pt", windows, sidecar, names, roles
        )
        return {"model": model, "sidecar": sidecar, "directory": dest}
    stats = _stats(
        dest / "pretrain",
        windows,
        roles,
        pretrain_fit,
    )
    center, scale = _target_scale(targets, pretrain_fit)
    pre_model = build_feature_enhanced(contract)
    if not (dest / "pretrain" / "model.pt").is_file():
        _log(f"pretrain {name} rows={pretrain_fit.size}")
        budget = epoch_budget(int(pretrain_fit.size), {})
        pre_model, pre_info = _fit_sequence(
            pre_model,
            windows,
            names,
            roles,
            stats,
            targets,
            pretrain_fit,
            pretrain_val,
            device,
            max_epochs=budget[0],
            patience=budget[1],
            learning_rate=1e-3,
            center=center,
            scale=scale,
            label=f"{name} pretrain",
        )
        save_checkpoint(
            dest / "pretrain" / "model.pt",
            pre_model,
            _sidecar(name, spec, stats, names, pre_info, contract),
        )
    else:
        _log(f"resume pretrain {name}")
        pre_model = build_feature_enhanced(contract)
        load_checkpoint(dest / "pretrain" / "model.pt", pre_model)
    _log(f"adapt {name} rows={adapt_fit.size}")
    adapted, info = _fit_sequence(
        pre_model,
        windows,
        names,
        roles,
        stats,
        targets,
        adapt_fit,
        adapt_val,
        device,
        max_epochs=ADAPT_EPOCHS,
        patience=ADAPT_PATIENCE,
        learning_rate=1e-3 * ADAPT_LR_SCALE,
        center=center,
        scale=scale,
        label=f"{name} adapt",
    )
    sidecar = _sidecar(name, spec, stats, names, info, contract)
    save_checkpoint(dest / "model.pt", adapted, sidecar)
    sealed = build_feature_enhanced(contract)
    loaded = load_checkpoint(dest / "model.pt", sealed)
    report = _forward_parity(
        adapted, sealed, windows, names, roles, loaded, pretrain_fit[:8]
    )
    del adapted
    sealed_note = {"reload": report, "export_verified": True}
    (dest / "sealed.json").write_text(
        json.dumps(sealed_note), encoding="utf-8"
    )
    return {"model": sealed, "sidecar": loaded, "directory": dest}


def train_hybrid(
    root: Path,
    windows: np.ndarray,
    tabular: np.ndarray,
    tabular_names: list[str],
    targets: np.ndarray,
    pretrain_fit: np.ndarray,
    pretrain_val: np.ndarray,
    adapt_fit: np.ndarray,
    adapt_val: np.ndarray,
    device: torch.device,
    *,
    skip_adapt: bool = False,
) -> dict[str, Any]:
    """Architecture C. Tabular rows are origin vectors, not a time axis."""
    if tabular.ndim != 2:
        raise ValueError("Hybrid tabular input must be rank 2.")
    dest = assert_private_output_path(
        root / "models_local" / "phase19_wave3" / "hybrid_c"
    )
    dest.mkdir(parents=True, exist_ok=True)
    names = channel_names_for("contextual")
    roles = roles_for(names)
    if (dest / "model.pt").is_file() and (dest / "sealed.json").is_file():
        _log("resume sealed hybrid")
        model = HybridLSTM(int(tabular.shape[1]))
        sidecar = load_checkpoint(dest / "model.pt", model)
        other = HybridLSTM(int(tabular.shape[1]))
        load_checkpoint(dest / "model.pt", other)
        _hybrid_parity(
            model,
            other,
            windows,
            names,
            roles,
            sidecar["channel_stats"],
            tabular,
            sidecar["tabular_stats"],
            sidecar,
            np.arange(min(8, windows.shape[0]), dtype=np.int64),
        )
        return {"model": model, "sidecar": sidecar, "directory": dest}
    stats = channel_stats_chunked(windows, pretrain_fit, roles, CONTEXT_STEPS)
    tab_stats = _tabular_stats(tabular, pretrain_fit)
    center, scale = _target_scale(targets, pretrain_fit)
    model = HybridLSTM(int(tabular.shape[1]))
    if not (dest / "pretrain" / "model.pt").is_file():
        _log(f"pretrain hybrid rows={pretrain_fit.size}")
        budget = epoch_budget(int(pretrain_fit.size), {})
        model, pre_info = _fit_hybrid(
            model,
            windows,
            names,
            roles,
            stats,
            tabular,
            tab_stats,
            targets,
            pretrain_fit,
            pretrain_val,
            device,
            max_epochs=budget[0],
            patience=budget[1],
            learning_rate=1e-3,
            center=center,
            scale=scale,
            label="hybrid pretrain",
        )
        save_checkpoint(
            dest / "pretrain" / "model.pt",
            model,
            _hybrid_sidecar(
                stats,
                tab_stats,
                names,
                tabular_names,
                pre_info,
                tabular.shape[1],
            ),
        )
    else:
        model = HybridLSTM(int(tabular.shape[1]))
        load_checkpoint(dest / "pretrain" / "model.pt", model)
    if skip_adapt:
        _log("skip hybrid adaptation; recent rows are below 80")
        adapted = model
        info = {
            "adaptation": "skipped",
            "epochs_ran": 0,
            "stopped_early": False,
            "curve": [],
            "best_val": None,
            "target_center": center,
            "target_scale": scale,
            "amp": amp_status(device)["mode"],
        }
    else:
        _log(f"adapt hybrid rows={adapt_fit.size}")
        adapted, info = _fit_hybrid(
            model,
            windows,
            names,
            roles,
            stats,
            tabular,
            tab_stats,
            targets,
            adapt_fit,
            adapt_val,
            device,
            max_epochs=ADAPT_EPOCHS,
            patience=ADAPT_PATIENCE,
            learning_rate=1e-3 * ADAPT_LR_SCALE,
            center=center,
            scale=scale,
            label="hybrid adapt",
        )
    sidecar = _hybrid_sidecar(
        stats, tab_stats, names, tabular_names, info, tabular.shape[1]
    )
    save_checkpoint(dest / "model.pt", adapted, sidecar)
    sealed = HybridLSTM(int(tabular.shape[1]))
    loaded = load_checkpoint(dest / "model.pt", sealed)
    report = _hybrid_parity(
        adapted,
        sealed,
        windows,
        names,
        roles,
        stats,
        tabular,
        tab_stats,
        loaded,
        pretrain_fit[:8],
    )
    del adapted
    (dest / "sealed.json").write_text(
        json.dumps({"reload": report, "export_verified": True}),
        encoding="utf-8",
    )
    return {"model": sealed, "sidecar": loaded, "directory": dest}


def predict_feature_lstm(
    model: torch.nn.Module,
    windows: ContemporaneousWindows,
    rows: np.ndarray,
    sidecar: dict[str, Any],
    contract: str,
    device: torch.device,
    *,
    hide_wearables: bool = False,
    session: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    names = sequence_names(contract)
    roles = sequence_roles(contract)
    transform = None
    if hide_wearables:
        from ml_research.phase18.masking import apply_scenario

        def transform(packed: np.ndarray) -> np.ndarray:
            return apply_scenario(packed, names, "missing_all_wearables")

    return _predict_sequence(
        model,
        windows,
        rows,
        names,
        roles,
        sidecar,
        device,
        transform,
        session=session,
    )


def predict_hybrid(
    model: HybridLSTM,
    windows: np.ndarray,
    tabular: np.ndarray,
    rows: np.ndarray,
    sidecar: dict[str, Any],
    device: torch.device,
    *,
    hide_wearables: bool = False,
    session: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    names = channel_names_for("contextual")
    roles = roles_for(names)
    stats = sidecar["channel_stats"]
    tab = np.array(tabular, copy=True)
    if hide_wearables:
        from ml_research.phase19.audit_run import WEARABLE_COLUMNS

        selected = list(sidecar["tabular_names"])
        for name in WEARABLE_COLUMNS:
            if name in selected:
                tab[:, selected.index(name)] = np.nan
    return _predict_hybrid_rows(
        model,
        windows,
        names,
        roles,
        stats,
        tab,
        sidecar["tabular_stats"],
        rows,
        sidecar,
        device,
        transform=_hide_wearables(names) if hide_wearables else None,
        session=session,
    )


def _hide_wearables(names: tuple[str, ...]):
    from ml_research.phase18.masking import apply_scenario

    def _apply(packed: np.ndarray) -> np.ndarray:
        return apply_scenario(packed, names, "missing_all_wearables")

    return _apply


def _stats(
    dest: Path,
    windows: ContemporaneousWindows,
    roles: tuple[Any, ...],
    rows: np.ndarray,
) -> list[dict[str, Any]]:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "channel_stats.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    stats = channel_stats_chunked(windows, rows, roles, CONTEXT_STEPS)
    plain = [
        {
            "center": float(row["center"]),
            "scale": float(row["scale"]),
            "method": str(row["method"]),
        }
        for row in stats
    ]
    path.write_text(json.dumps(plain), encoding="utf-8")
    return plain


def _target_scale(
    targets: np.ndarray, rows: np.ndarray
) -> tuple[float, float]:
    sample = np.asarray(targets[rows], dtype=np.float64)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    center = float(sample.mean())
    scale = float(sample.std())
    if scale < 1e-6:
        scale = 1.0
    return center, scale


def _tabular_stats(
    tabular: np.ndarray, rows: np.ndarray
) -> list[dict[str, float]]:
    block = np.asarray(tabular[rows], dtype=np.float64)
    stats = []
    for col in range(block.shape[1]):
        values = block[:, col]
        values = values[np.isfinite(values)]
        if values.size == 0:
            stats.append({"center": 0.0, "scale": 1.0})
            continue
        center = float(values.mean())
        scale = float(values.std())
        if scale < 1e-6:
            scale = 1.0
        stats.append({"center": center, "scale": scale})
    return stats


def _fit_sequence(
    model: torch.nn.Module,
    windows: ContemporaneousWindows,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    targets: np.ndarray,
    fit_rows: np.ndarray,
    val_rows: np.ndarray,
    device: torch.device,
    *,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    center: float,
    scale: float,
    label: str,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    config = TrainConfig(
        seed=42,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=256,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        loss="pinball",
    )
    batch_fn = _indexed_batches(
        windows, names, roles, stats, fit_rows, val_rows
    )
    return _run_loop(
        model,
        device,
        config,
        fit_rows,
        val_rows,
        targets,
        center,
        scale,
        label,
        batch_fn,
        lambda packed, _tab: model(packed),
    )


def _fit_hybrid(
    model: HybridLSTM,
    windows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    tabular: np.ndarray,
    tab_stats: list[dict[str, float]],
    targets: np.ndarray,
    fit_rows: np.ndarray,
    val_rows: np.ndarray,
    device: torch.device,
    *,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    center: float,
    scale: float,
    label: str,
) -> tuple[HybridLSTM, dict[str, Any]]:
    config = TrainConfig(
        seed=42,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=256,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        loss="pinball",
    )

    sequence_fn = _indexed_batches(
        windows, names, roles, stats, fit_rows, val_rows
    )
    tabular_fn = _indexed_tabular(tabular, tab_stats, fit_rows, val_rows)

    def _batch(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return sequence_fn(rows), tabular_fn(rows)

    return _run_loop(
        model,
        device,
        config,
        fit_rows,
        val_rows,
        targets,
        center,
        scale,
        label,
        _batch,
        lambda packed, tab: model(packed, tab),
    )


def _run_loop(
    model: torch.nn.Module,
    device: torch.device,
    config: TrainConfig,
    fit_rows: np.ndarray,
    val_rows: np.ndarray,
    targets: np.ndarray,
    center: float,
    scale: float,
    label: str,
    batch_fn: Any,
    forward: Any,
) -> tuple[Any, dict[str, Any]]:
    set_torch_seed(config.seed)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    amp = amp_status(device)
    use_bf16 = amp["mode"] == "bf16" and config.use_bf16
    pool = TransferPool(device, n_slots=4)
    scaled = _scale_targets(targets, center, scale)
    weights = torch.ones(scaled.shape[1], dtype=torch.float32, device=device)
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_state = None
    best_val = float("inf")
    stale = 0
    stopped = False
    curve: list[dict[str, float]] = []
    rng = np.random.default_rng(config.seed)
    try:
        for epoch in range(int(config.max_epochs)):
            model.train()
            ids = np.asarray(fit_rows, dtype=np.int64)[
                rng.permutation(len(fit_rows))
            ]
            total_t = torch.zeros((), dtype=torch.float64, device=device)
            count = 0
            for step_idx, start in enumerate(
                range(0, len(ids), config.batch_size)
            ):
                chosen = ids[start : start + config.batch_size]
                packed, tab = _as_pair(batch_fn(chosen))
                loss_t, seen = _step(
                    model,
                    forward,
                    opt,
                    packed,
                    tab,
                    scaled[chosen],
                    weights,
                    device,
                    use_bf16,
                    train=True,
                    pool=pool,
                    slot_base=(step_idx % 2) * 2,
                )
                total_t = total_t + loss_t.to(dtype=torch.float64) * seen
                count += seen
            total = float(total_t.item())
            if not np.isfinite(total):
                raise RuntimeError(
                    f"{label} produced non-finite training loss."
                )
            val_loss = _validate(
                model,
                forward,
                batch_fn,
                scaled,
                val_rows,
                weights,
                device,
                use_bf16,
                config.batch_size,
                pool,
            )
            curve.append(
                {
                    "epoch": float(epoch + 1),
                    "train_loss": total / max(count, 1),
                    "val_loss": val_loss,
                }
            )
            _log(
                f"{label} epoch {epoch + 1} "
                f"train {curve[-1]['train_loss']:.4f} "
                f"val {val_loss:.4f}"
            )
            if np.isfinite(val_loss) and val_loss + 1e-6 < best_val:
                best_val = val_loss
                stale = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= int(config.patience):
                    stopped = True
                    break
        if best_state is None:
            raise RuntimeError(f"{label} produced no finite validation loss.")
        model.load_state_dict(best_state)
    finally:
        model.to("cpu")
        release_gpu()
    model.eval()
    return model, {
        "best_val": best_val,
        "epochs_ran": len(curve),
        "stopped_early": stopped,
        "curve": curve,
        "target_center": center,
        "target_scale": scale,
        "amp": "bf16" if use_bf16 else "fp32",
    }


def _as_pair(batch: Any) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(batch, tuple):
        return batch
    return batch, None


def _step(
    model: torch.nn.Module,
    forward: Any,
    opt: torch.optim.Optimizer | None,
    packed: np.ndarray,
    tab: np.ndarray | None,
    target: np.ndarray,
    weights: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    *,
    train: bool,
    pool: TransferPool | None = None,
    slot_base: int = 0,
) -> tuple[torch.Tensor, int]:
    if pool is None:
        xb = torch.from_numpy(np.ascontiguousarray(packed)).to(device)
        tb = None
        if tab is not None:
            tb = torch.from_numpy(np.ascontiguousarray(tab)).to(device)
    else:
        xb = pool.fill(packed, slot_base)
        tb = None if tab is None else pool.fill(tab, slot_base + 1)
    yb = torch.from_numpy(np.ascontiguousarray(target)).to(device)
    if train and opt is not None:
        opt.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
    ):
        pred = forward(xb, tb) if tb is not None else forward(xb, None)
        loss = sequence_loss(pred, yb, "pinball", weights)
    try:
        if train and opt is not None:
            loss.backward()
            opt.step()
        seen = int(xb.shape[0])
        return loss.detach(), seen
    finally:
        if pool is not None:
            pool.release(slot_base)
            if tab is not None:
                pool.release(slot_base + 1)


def _validate(
    model: torch.nn.Module,
    forward: Any,
    batch_fn: Any,
    scaled: np.ndarray,
    rows: np.ndarray,
    weights: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    pool: TransferPool | None = None,
) -> float:
    model.eval()
    total_t = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    ids = np.asarray(rows, dtype=np.int64)
    with torch.no_grad():
        for step_idx, start in enumerate(range(0, len(ids), batch_size)):
            chosen = ids[start : start + batch_size]
            packed, tab = _as_pair(batch_fn(chosen))
            loss_t, seen = _step(
                model,
                forward,
                None,
                packed,
                tab,
                scaled[chosen],
                weights,
                device,
                use_bf16,
                train=False,
                pool=pool,
                slot_base=(step_idx % 2) * 2,
            )
            total_t = total_t + loss_t.to(dtype=torch.float64) * seen
            count += seen
    if count == 0:
        return float("inf")
    return float(total_t.item()) / count


def _scale_targets(
    targets: np.ndarray, center: float, scale: float
) -> np.ndarray:
    out = np.asarray(targets, dtype=np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = (out[finite] - np.float32(center)) / np.float32(scale)
    return out


def _pack_tabular(
    tabular: np.ndarray,
    rows: np.ndarray,
    stats: list[dict[str, float]],
) -> np.ndarray:
    block = np.asarray(tabular[rows], dtype=np.float32)
    scaled = np.zeros(block.shape, dtype=np.float32)
    mask = np.isfinite(block).astype(np.float32)
    for col, item in enumerate(stats):
        keep = mask[:, col] > 0.5
        scaled[keep, col] = (
            block[keep, col] - np.float32(item["center"])
        ) / np.float32(item["scale"])
    return np.concatenate([scaled, mask], axis=1)


def _predict_sequence(
    model: torch.nn.Module,
    windows: Any,
    rows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    sidecar: dict[str, Any],
    device: torch.device,
    transform: Any = None,
    session: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    stats = sidecar["channel_stats"]
    chosen = np.asarray(rows, dtype=np.int64)
    median = np.full((chosen.size, 48), np.nan, dtype=np.float32)
    quantiles = np.full((chosen.size, 48, 3), np.nan, dtype=np.float32)
    owned = not session
    if owned:
        model = model.to(device)
    model.eval()
    use_bf16 = sidecar.get("amp") == "bf16" and device.type == "cuda"
    center = float(sidecar["target_center"])
    scale = float(sidecar["target_scale"])
    try:
        with torch.no_grad():
            if chosen.size:
                raw = _score_windows(
                    model,
                    windows,
                    chosen,
                    names,
                    roles,
                    stats,
                    device,
                    use_bf16,
                    transform,
                )
                restored = raw.astype(np.float64) * scale + center
                quantiles[:] = restored.astype(np.float32)
                median[:] = restored[:, :, 1].astype(np.float32)
    finally:
        if owned:
            model.to("cpu")
            release_gpu()
    return median, quantiles


def _predict_hybrid_rows(
    model: HybridLSTM,
    windows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    tabular: np.ndarray,
    tab_stats: list[dict[str, float]],
    rows: np.ndarray,
    sidecar: dict[str, Any],
    device: torch.device,
    transform: Any = None,
    session: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.asarray(rows, dtype=np.int64)
    median = np.full((chosen.size, 48), np.nan, dtype=np.float32)
    quantiles = np.full((chosen.size, 48, 3), np.nan, dtype=np.float32)
    owned = not session
    if owned:
        model = model.to(device)
    model.eval()
    use_bf16 = sidecar.get("amp") == "bf16" and device.type == "cuda"
    center = float(sidecar["target_center"])
    scale = float(sidecar["target_scale"])
    try:
        with torch.no_grad():
            if chosen.size:
                raw = _score_hybrid(
                    model,
                    windows,
                    chosen,
                    names,
                    roles,
                    stats,
                    tabular,
                    tab_stats,
                    device,
                    use_bf16,
                    transform,
                )
                restored = raw.astype(np.float64) * scale + center
                quantiles[:] = restored.astype(np.float32)
                median[:] = restored[:, :, 1].astype(np.float32)
    finally:
        if owned:
            model.to("cpu")
            release_gpu()
    return median, quantiles


def _indexed_batches(
    windows: Any,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    fit_rows: np.ndarray,
    val_rows: np.ndarray,
) -> Any:
    needed = np.concatenate(
        [
            np.asarray(fit_rows, dtype=np.int64),
            np.asarray(val_rows, dtype=np.int64),
        ]
    )
    materialized = materialize_packs(
        windows, needed, names, roles, stats, CONTEXT_STEPS
    )
    if materialized is None:
        return lambda rows: pack_rows(
            windows, rows, names, roles, stats, CONTEXT_STEPS
        )
    return materialized.take


def _indexed_tabular(
    tabular: np.ndarray,
    stats: list[dict[str, float]],
    fit_rows: np.ndarray,
    val_rows: np.ndarray,
) -> Any:
    needed = np.unique(
        np.concatenate(
            [
                np.asarray(fit_rows, dtype=np.int64),
                np.asarray(val_rows, dtype=np.int64),
            ]
        )
    )
    packed = _pack_tabular(tabular, needed, stats)
    stored = PackedRows(needed, packed)

    def _take(rows: np.ndarray) -> np.ndarray:
        return stored.take(rows)

    return _take


def _score_windows(
    model: torch.nn.Module,
    windows: Any,
    rows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    device: torch.device,
    use_bf16: bool,
    transform: Any,
) -> np.ndarray:
    return _score_prepared(
        model,
        windows,
        rows,
        names,
        roles,
        stats,
        device,
        use_bf16,
        transform,
        None,
    )


def _score_hybrid(
    model: torch.nn.Module,
    windows: Any,
    rows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    tabular: np.ndarray,
    tab_stats: list[dict[str, float]],
    device: torch.device,
    use_bf16: bool,
    transform: Any,
) -> np.ndarray:
    tabular_rows = _indexed_tabular(tabular, tab_stats, rows, rows[:0])
    return _score_prepared(
        model,
        windows,
        rows,
        names,
        roles,
        stats,
        device,
        use_bf16,
        transform,
        tabular_rows,
    )


def _score_prepared(
    model: torch.nn.Module,
    windows: Any,
    rows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    device: torch.device,
    use_bf16: bool,
    transform: Any,
    tabular_rows: Any,
) -> np.ndarray:
    materialized = materialize_packs(
        windows, rows, names, roles, stats, CONTEXT_STEPS
    )
    if materialized is not None:
        packed = materialized.take(rows)
        if transform is not None:
            packed = transform(packed)
        tabular = None if tabular_rows is None else tabular_rows(rows)
        return _score_packed(model, packed, device, use_bf16, tabular)
    parts: list[np.ndarray] = []
    for start in range(0, int(rows.shape[0]), 256):
        batch = rows[start : start + 256]
        packed = pack_rows(windows, batch, names, roles, stats, CONTEXT_STEPS)
        if transform is not None:
            packed = transform(packed)
        tabular = None if tabular_rows is None else tabular_rows(batch)
        parts.append(_score_packed(model, packed, device, use_bf16, tabular))
    return np.concatenate(parts, axis=0)


def _score_packed(
    model: torch.nn.Module,
    packed: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    tabular: np.ndarray | None,
) -> np.ndarray:
    raw, _size, _measured = predict_matching_reference(
        model,
        packed,
        device,
        use_bf16=use_bf16,
        tabular=tabular,
        probe_key=id(model),
    )
    return raw


def _sidecar(
    name: str,
    spec: Any,
    stats: list[dict[str, Any]],
    names: tuple[str, ...],
    info: dict[str, Any],
    contract: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "contract": contract,
        "architecture": "B",
        "spec": spec.as_dict(),
        "channel_names": list(names),
        "channel_stats": stats,
        "target_center": info["target_center"],
        "target_scale": info["target_scale"],
        "amp": info["amp"],
        "epochs_ran": info["epochs_ran"],
        "curve": info["curve"],
        "export_before_evaluation": True,
    }


def _hybrid_sidecar(
    stats: list[dict[str, Any]],
    tab_stats: list[dict[str, float]],
    names: tuple[str, ...],
    tabular_names: list[str],
    info: dict[str, Any],
    n_tabular: int,
) -> dict[str, Any]:
    from ml_research.phase19.parameters import REGISTRY_VERSION

    return {
        "name": "hybrid_c",
        "architecture": "C",
        "sequence_channels": list(names),
        "channel_stats": stats,
        "tabular_width": int(n_tabular),
        "tabular_names": list(tabular_names),
        "tabular_contract": REGISTRY_VERSION,
        "tabular_layout": "values_then_missing_mask",
        "tabular_stats": tab_stats,
        "target_center": info["target_center"],
        "target_scale": info["target_scale"],
        "amp": info["amp"],
        "epochs_ran": info["epochs_ran"],
        "curve": info["curve"],
        "packed_width": 38,
        "context_length": CONTEXT_STEPS,
        "export_before_evaluation": True,
    }


def _forward_parity(
    trained: torch.nn.Module,
    restored: torch.nn.Module,
    windows: ContemporaneousWindows,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    sidecar: dict[str, Any],
    rows: np.ndarray,
) -> dict[str, Any]:
    device = torch.device("cpu")
    left, _q = _predict_sequence(
        trained, windows, rows, names, roles, sidecar, device
    )
    right, _r = _predict_sequence(
        restored, windows, rows, names, roles, sidecar, device
    )
    report = numerical_parity(left, right, atol=RELOAD_ATOL_MGDL)
    if not report["equivalent"]:
        raise ExportBeforeEvaluationError(
            "Reloaded Architecture B is not the trained network."
        )
    return {"max_abs_mgdl": report["max_abs_mgdl"], "equivalent": True}


def _hybrid_parity(
    trained: HybridLSTM,
    restored: HybridLSTM,
    windows: np.ndarray,
    names: tuple[str, ...],
    roles: tuple[Any, ...],
    stats: list[dict[str, Any]],
    tabular: np.ndarray,
    tab_stats: list[dict[str, float]],
    sidecar: dict[str, Any],
    rows: np.ndarray,
) -> dict[str, Any]:
    device = torch.device("cpu")
    left, _q = _predict_hybrid_rows(
        trained,
        windows,
        names,
        roles,
        stats,
        tabular,
        tab_stats,
        rows,
        sidecar,
        device,
    )
    right, _r = _predict_hybrid_rows(
        restored,
        windows,
        names,
        roles,
        stats,
        tabular,
        tab_stats,
        rows,
        sidecar,
        device,
    )
    report = numerical_parity(left, right, atol=RELOAD_ATOL_MGDL)
    if not report["equivalent"]:
        raise ExportBeforeEvaluationError(
            "Reloaded Architecture C is not the trained network."
        )
    return {"max_abs_mgdl": report["max_abs_mgdl"], "equivalent": True}


def _require_reload(
    model: torch.nn.Module,
    path: Path,
    windows: ContemporaneousWindows,
    sidecar: dict[str, Any],
    names: tuple[str, ...],
    roles: tuple[Any, ...],
) -> None:
    other = build_feature_enhanced(str(sidecar["contract"]))
    load_checkpoint(path, other)
    rows = np.arange(min(8, windows.shape[0]), dtype=np.int64)
    _forward_parity(model, other, windows, names, roles, sidecar, rows)
